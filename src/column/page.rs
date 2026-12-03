//! One page of a column chunk: header validation, preparation (checksum verification,
//! decompression, level framing and classification), lazy dictionary loading, and
//! per-step decoding or skipping into caller buffers.

use super::chunk::{TypeEncodings, ValuesLayout};
use super::output::{AncestorValidity, ChunkBytes, Stopped};
use crate::encoding::alp::{AlpCursor, AlpValueType};
use crate::encoding::byte_stream_split::{SplitCursor, SplitValues};
use crate::encoding::delta_binary_packed::{DeltaCursor, DeltaValueType};
use crate::encoding::delta_byte_array::{DeltaByteArrayState, DeltaByteArrayValues};
use crate::encoding::delta_length_byte_array::{DeltaLengthCursor, DeltaLengthValues};
use crate::encoding::dictionary::{
    DictionaryBuffer, DictionaryOutput, DictionaryValues, begin_dictionary_indices,
    decode_dictionary_step,
};
use crate::encoding::plain::{
    advance_plain_bits, advance_plain_fixed_values, check_plain_page_end, decode_plain_step,
    skip_plain_byte_arrays,
};
use crate::encoding::rle::{
    BitRleDecoder, LevelRleDecoder, LevelRun, PageLevels, RleBooleanCursor, RleDecoder,
    bit_width_for_max,
};
use crate::encoding::{
    CodesDecode, Conversion, PageRows, RowValidity, Step, StoredForm, Target, ValuesDecode,
    truncated_byte_arrays,
};
use crate::errors::{ByteArrayTruncated, DecodeError, ReadError, Unsupported};
use crate::page::header::{PageHeader, PageKind};
use crate::page::{
    Codec, Codecs, PageLayout, decompress_section, ensure_scratch, frame_v1_bit_packed_body,
    frame_v1_nullable_body, verify_checksum,
};
use crate::primitives::{
    BitCursor, Bits, BitsMut, ValidityWindow, copy_bits, count_ones_bits, fill_bits,
    levels_ge_mask_64, levels_ge_mask_tail, write_word_bits,
};
use crate::types::Encoding;

/// What a read writes: the chunk's values, or the dictionary indices of a chunk read as
/// codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Decode {
    /// How the chunk's values are decoded. Even a read of codes decodes values: the
    /// dictionary page's.
    pub(super) values: ValuesDecode,
    /// The codes a dictionary-encoded page's rows are written as, when the read asked for
    /// them. The reader's `page_begin` turns away every other data page of such a chunk.
    pub(super) codes: Option<CodesDecode>,
}

impl Decode {
    /// How the rows take up the values buffer, which decides the part of it each decode
    /// step is handed ([`Target::values`]).
    pub(super) const fn values_layout(self) -> ValuesLayout {
        match self.codes {
            Some(codes) => ValuesLayout::Fixed {
                value_size: codes.code_width.bytes(),
            },
            None => match self.values {
                ValuesDecode::Fixed(value_width) => ValuesLayout::Fixed {
                    value_size: value_width.bytes(),
                },
                ValuesDecode::Converted(conversion) => ValuesLayout::Fixed {
                    value_size: conversion.output_width().bytes(),
                },
                ValuesDecode::Bits => ValuesLayout::Bitmap,
                ValuesDecode::ByteArray { .. } => ValuesLayout::Variable,
            },
        }
    }

    /// How the chunk's PLAIN pages store a value, recovered from [`Self::values`].
    const fn stored_form(self) -> StoredForm {
        match self.values {
            ValuesDecode::Fixed(value_width) => StoredForm::Fixed(value_width),
            ValuesDecode::Bits => StoredForm::Bits,
            ValuesDecode::ByteArray { .. } => StoredForm::ByteArray,
            ValuesDecode::Converted(conversion) => match conversion.stored_width() {
                Some(value_width) => StoredForm::Fixed(value_width),
                None => StoredForm::ByteArray,
            },
        }
    }
}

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
    /// encoding: the decompressed body starts with `bit_width` bits a row, packed from
    /// the most significant bit of each byte down, in whole bytes and with no length
    /// prefix, followed by dense values.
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
    /// Maximum definition level (`0` for required, `1` for flat optional, `>= 2` inside
    /// optional structs).
    pub(super) definition_level_max: u8,
    /// How the chunk's pages are compressed, or `None` when they are stored as they are.
    pub(super) codec: Option<Codec>,
}

impl ChunkShape {
    /// Whether the chunk has definition levels (`definition_level_max > 0`).
    pub(super) const fn nullable(self) -> bool {
        self.definition_level_max > 0
    }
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

/// Where a page's stored body is in the file, and the checksum it must match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct StoredBody {
    /// Offset in the file of the page's header, for error reporting.
    pub(super) page_offset: u64,
    /// Offset in the file of the body.
    pub(super) offset: u64,
    /// Stored byte length of the body (`header.compressed_size`).
    pub(super) size: u32,
    /// The CRC-32 the stored body must match, when the header has one and verification is
    /// on.
    pub(super) crc: Option<u32>,
}

impl StoredBody {
    /// The [`Stopped::MissingBytes`] range that holds the body.
    pub(super) const fn missing_bytes(self) -> Stopped {
        Stopped::MissingBytes {
            start: self.offset,
            end: self.offset + self.size as u64,
        }
    }

    /// The stored body, or `None` when `bytes` does not hold all of it.
    pub(super) fn fetch(self, bytes: ChunkBytes<'_>) -> Option<&[u8]> {
        bytes.from(self.offset).get(..self.size as usize)
    }

    /// The stored body with its checksum verified, or `Ok(None)` when `bytes` does not
    /// hold all of it.
    fn fetch_and_verify(self, bytes: ChunkBytes<'_>) -> Result<Option<&[u8]>, ReadError> {
        let Some(body) = self.fetch(bytes) else {
            return Ok(None);
        };
        if let Some(expected) = self.crc {
            verify_checksum(body, expected).map_err(|source| ReadError::Page {
                offset: self.page_offset,
                source,
            })?;
        }
        Ok(Some(body))
    }
}

/// What a chunk's pages share, and the reader's reusable buffers for preparing and
/// decoding one.
pub(super) struct PrepareContext<'a> {
    /// How the chunk's PLAIN pages store a value.
    pub(super) stored_form: StoredForm,
    /// Maximum definition level of the chunk (`0` for required or dictionary pages).
    pub(super) definition_level_max: u8,
    pub(super) codecs: &'a mut Codecs,
    pub(super) scratch: &'a mut Vec<u8>,
    /// A `DELTA_BYTE_ARRAY` page's decoder and the value before its next, which outlive
    /// a page: a page that begins sets them.
    pub(super) delta_byte_array: &'a mut DeltaByteArrayState,
}

/// What a data page's header says about its body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PendingPage {
    pub(super) body: StoredBody,
    /// Uncompressed byte length of the page body (`header.uncompressed_size`).
    pub(super) uncompressed_size: u32,
    /// How the page body (or V2 values section) is compressed, or `None` when it is
    /// stored as it is.
    pub(super) codec: Option<Codec>,
    /// How the page's values are encoded.
    pub(super) encoding: PageEncoding,
    /// On-disk body layout.
    pub(super) format: PageFormat,
}

/// Outcome of [`PendingPage::prepare`].
enum Prepared {
    /// The page is ready to decode from.
    Ready(ReadyPage),
    /// The whole page was decompressed straight into the caller's values.
    Written,
    /// `bytes` does not hold the page's stored body.
    Missing(Stopped),
}

impl PendingPage {
    /// Fetches the body, verifies its checksum, and makes the page ready to decode:
    /// decompressed if need be, its levels classified, its sizes checked.
    ///
    /// With `direct`, a compressed PLAIN page with no nulls is decompressed straight into
    /// the caller's values instead, saving the copy out of the scratch (measured at up to
    /// 2.5x on values a codec cannot shrink; `docs/perf/column-read.md`).
    ///
    /// Kept out of line: it runs once per page, and inlining it into the per-batch
    /// read loop spills that loop's state to the stack (measured: `int32_small_pages`).
    #[inline(never)]
    fn prepare(
        self,
        bytes: ChunkBytes<'_>,
        value_count: u32,
        context: &mut PrepareContext<'_>,
        direct: Option<&mut Target<'_>>,
    ) -> Result<Prepared, ReadError> {
        let Some(body) = self.body.fetch_and_verify(bytes)? else {
            return Ok(Prepared::Missing(self.body.missing_bytes()));
        };
        self.prepare_body(body, value_count, context, direct)
            .map_err(|err| err.into_read_error(self.body.page_offset))
    }

    /// [`Self::prepare`] after the body is fetched and verified.
    fn prepare_body(
        self,
        body: &[u8],
        value_count: u32,
        context: &mut PrepareContext<'_>,
        direct: Option<&mut Target<'_>>,
    ) -> Result<Prepared, DecodeError> {
        // A required page is values alone, and a V2 page stores its levels uncompressed
        // ahead of its values. A V1 nullable page compresses both together.
        // `parse_page_header` found a V2 page's levels to fit both of its sizes.
        let (levels_start, levels_size, levels) = match self.format {
            PageFormat::V1Nullable => {
                return self.prepare_v1_nullable(body, value_count, context);
            }
            PageFormat::V1BitPackedNullable => {
                return self.prepare_v1_bit_packed(body, value_count, context);
            }
            PageFormat::Required => (0, 0, PageLevels::AllValid),
            PageFormat::V2Nullable {
                rep_levels_size,
                def_levels_size,
            } => {
                let levels_size = rep_levels_size + def_levels_size;
                let levels = classify_levels(
                    &body[rep_levels_size as usize..levels_size as usize],
                    LevelsEncoding::Rle,
                    context.definition_level_max,
                    self.uncompressed_size - levels_size,
                    value_count,
                    context.stored_form,
                    self.encoding,
                )?;
                (rep_levels_size, levels_size, levels)
            }
        };
        let layout = PageLayout {
            levels_start,
            values_start: levels_size,
            values_end: self.uncompressed_size,
        };
        let Some(codec) = self.codec else {
            return ReadyPage::new(
                false,
                layout,
                levels,
                self.encoding,
                body,
                value_count,
                context.delta_byte_array,
            )
            .map(Prepared::Ready);
        };
        let (stored_levels, stored_values) = body.split_at(levels_size as usize);
        if let Some(target) = direct
            && self.encoding == PageEncoding::Plain
            && matches!(levels, PageLevels::AllValid)
        {
            decompress_section(context.codecs, codec, stored_values, target.values)?;
            if let Some(validity) = target.validity.as_deref_mut() {
                fill_bits(validity, target.bit_offset, target.row_count as usize, true);
            }
            return Ok(Prepared::Written);
        }
        let scratch = ensure_scratch(context.scratch, self.uncompressed_size as usize);
        let (scratch_levels, scratch_values) = scratch.split_at_mut(levels_size as usize);
        scratch_levels.copy_from_slice(stored_levels);
        decompress_section(context.codecs, codec, stored_values, scratch_values)?;
        ReadyPage::new(
            true,
            layout,
            levels,
            self.encoding,
            scratch,
            value_count,
            context.delta_byte_array,
        )
        .map(Prepared::Ready)
    }

    /// Prepares a V1 nullable page with `RLE` levels, which are found only once the body
    /// is decompressed.
    fn prepare_v1_nullable(
        self,
        body: &[u8],
        value_count: u32,
        context: &mut PrepareContext<'_>,
    ) -> Result<Prepared, DecodeError> {
        let buf: &[u8] = if let Some(codec) = self.codec {
            let scratch = ensure_scratch(context.scratch, self.uncompressed_size as usize);
            decompress_section(context.codecs, codec, body, scratch)?;
            scratch
        } else {
            body
        };
        let layout = frame_v1_nullable_body(buf)?;
        let levels = classify_levels(
            layout.slices(buf).0,
            LevelsEncoding::Rle,
            context.definition_level_max,
            layout.values_bytes(),
            value_count,
            context.stored_form,
            self.encoding,
        )?;
        let in_scratch = self.codec.is_some();
        ReadyPage::new(
            in_scratch,
            layout,
            levels,
            self.encoding,
            buf,
            value_count,
            context.delta_byte_array,
        )
        .map(Prepared::Ready)
    }

    /// Prepares a V1 nullable page whose definition levels are in the deprecated
    /// `BIT_PACKED` encoding.
    ///
    /// For flat columns (`definition_level_max == 1`), the bits of each level byte are
    /// reversed in place in the scratch buffer so the levels become a standard 1-bit
    /// LSB-first bit-packed run. For nested columns (`definition_level_max >= 2`),
    /// [`LevelRleDecoder`] reads the MSB-first stream directly without copying
    /// uncompressed pages.
    fn prepare_v1_bit_packed(
        self,
        body: &[u8],
        value_count: u32,
        context: &mut PrepareContext<'_>,
    ) -> Result<Prepared, DecodeError> {
        let definition_level_max = context.definition_level_max;
        if definition_level_max == 1 {
            let scratch = ensure_scratch(context.scratch, self.uncompressed_size as usize);
            if let Some(codec) = self.codec {
                decompress_section(context.codecs, codec, body, scratch)?;
            } else {
                // A page stored as it is has its two sizes equal (`parse_page_header`).
                scratch.copy_from_slice(body);
            }
            let layout = frame_v1_bit_packed_body(scratch, value_count, 1)?;
            for byte in &mut scratch[..layout.values_start as usize] {
                *byte = byte.reverse_bits();
            }
            let levels = classify_levels(
                layout.slices(scratch).0,
                LevelsEncoding::BitPackedReversed,
                1,
                layout.values_bytes(),
                value_count,
                context.stored_form,
                self.encoding,
            )?;
            return ReadyPage::new(
                true,
                layout,
                levels,
                self.encoding,
                scratch,
                value_count,
                context.delta_byte_array,
            )
            .map(Prepared::Ready);
        }
        let buf: &[u8] = if let Some(codec) = self.codec {
            let scratch = ensure_scratch(context.scratch, self.uncompressed_size as usize);
            decompress_section(context.codecs, codec, body, scratch)?;
            scratch
        } else {
            body
        };
        let layout =
            frame_v1_bit_packed_body(buf, value_count, bit_width_for_max(definition_level_max))?;
        let levels = classify_levels(
            layout.slices(buf).0,
            LevelsEncoding::BitPackedMsb,
            definition_level_max,
            layout.values_bytes(),
            value_count,
            context.stored_form,
            self.encoding,
        )?;
        let in_scratch = self.codec.is_some();
        ReadyPage::new(
            in_scratch,
            layout,
            levels,
            self.encoding,
            buf,
            value_count,
            context.delta_byte_array,
        )
        .map(Prepared::Ready)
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
    let unsupported = |feature| ReadError::Unsupported { offset, feature };
    let stored_form = shape.stored_form;
    let (value_count, raw_encoding, codec, format) = match header.kind {
        PageKind::Index => return Ok(ParsedHeader::Index),
        PageKind::Dictionary(_) if !stored_form.allows_dictionary() => {
            return Err(ReadError::UnexpectedDictionary { offset });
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
            let format = if shape.nullable() {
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
            let format = if shape.nullable() {
                // A non-repeated column has no repetition levels, but one writer stores 2
                // bytes of them anyway (an empty run of bit width 0, in parquet-testing's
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
                    return Err(ReadError::LevelsInvalid { offset });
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
                    return Err(ReadError::LevelsInvalid { offset });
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
    validate_header_sizes(header, value_count, &page, stored_form, offset)?;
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
        None => Err(ReadError::EncodingNotAllowed { offset, encoding }),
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
    offset: u64,
) -> Result<(), ReadError> {
    if page.codec.is_none() && header.compressed_size != header.uncompressed_size {
        return Err(ReadError::SizesDiffer {
            offset,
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
        )
        .map_err(|err| err.into_read_error(offset)),
        PageFormat::V1Nullable
        | PageFormat::V1BitPackedNullable
        | PageFormat::V2Nullable { .. } => Ok(()),
    }
}

/// How a nullable page's definition levels are encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LevelsEncoding {
    /// An RLE/bit-packed hybrid stream.
    Rle,
    /// `BIT_PACKED` 1-bit levels already reversed into LSB-first order.
    BitPackedReversed,
    /// Deprecated V1 `BIT_PACKED` multi-bit (`2..=8`) levels in MSB-first order.
    BitPackedMsb,
}

/// Classifies a nullable page's definition levels and checks its `values_size` bytes of
/// values against them.
fn classify_levels(
    levels: &[u8],
    levels_encoding: LevelsEncoding,
    definition_level_max: u8,
    values_size: u32,
    value_count: u32,
    stored_form: StoredForm,
    encoding: PageEncoding,
) -> Result<PageLevels, DecodeError> {
    let levels = match levels_encoding {
        LevelsEncoding::Rle => match definition_level_max {
            0 => return Err(DecodeError::LevelsInvalid),
            1 => BitRleDecoder::classify(levels, value_count)?,
            2..=u8::MAX => LevelRleDecoder::classify(levels, value_count, definition_level_max)?,
        },
        LevelsEncoding::BitPackedReversed => match definition_level_max {
            1 => BitRleDecoder::classify_bit_packed(levels, value_count)?,
            0 | 2..=u8::MAX => return Err(DecodeError::LevelsInvalid),
        },
        LevelsEncoding::BitPackedMsb => match definition_level_max {
            0 | 1 => return Err(DecodeError::LevelsInvalid),
            2..=u8::MAX => {
                LevelRleDecoder::classify_bit_packed_msb(levels, value_count, definition_level_max)?
            }
        },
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
) -> Result<(), DecodeError> {
    let values_size_error = |values, expected| DecodeError::ValuesSize {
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
        (PageLevels::AllNull { .. }, _) => {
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
        (PageLevels::BitMixed(_) | PageLevels::MultiMixed(_), StoredForm::Fixed(value_width)) => {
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
        (PageLevels::BitMixed(_) | PageLevels::MultiMixed(_), StoredForm::Bits) => {
            let size_max = u64::from(value_count.div_ceil(8));
            if u64::from(values_size) > size_max {
                return Err(values_size_error(value_count, size_max));
            }
        }
        (
            PageLevels::AllValid | PageLevels::BitMixed(_) | PageLevels::MultiMixed(_),
            StoredForm::ByteArray,
        ) => {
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

/// Ancestor validity bitmaps kept in inline stack [`BitCursor`]s during a multi-bit level
/// decode step; schemas nested deeper than 8 optional structs fall back to direct bit
/// writes for the remaining ancestors.
const INLINE_ANCESTOR_CURSORS: usize = 8;

/// Applies one validated run of definition levels to `ancestors`, streaming the first
/// `cursors.len()` ancestors through persistent [`BitCursor`]s and falling back to direct
/// bit writes for any overflow ancestors beyond [`INLINE_ANCESTOR_CURSORS`].
#[inline]
fn apply_level_run_to_ancestors(
    ancestors: &mut [AncestorValidity<'_>],
    cursors: &mut [BitCursor],
    bit_offset: usize,
    run: LevelRun<'_>,
) {
    let (inline, overflow) = ancestors.split_at_mut(cursors.len());
    match run {
        LevelRun::Repeated { value, count } => {
            for (ancestor, cursor) in inline.iter_mut().zip(cursors.iter_mut()) {
                let is_valid = value >= ancestor.threshold;
                cursor.push_repeated(ancestor.bitmap, is_valid, count);
                if !is_valid {
                    ancestor.null_count += count;
                }
            }
            if !overflow.is_empty() {
                for ancestor in overflow {
                    let is_valid = value >= ancestor.threshold;
                    fill_bits(ancestor.bitmap, bit_offset, count as usize, is_valid);
                    if !is_valid {
                        ancestor.null_count += count;
                    }
                }
            }
        }
        LevelRun::BitPlanes2 { bit0, bit1, count } => {
            // `validate_ancestors` enforces `1 <= threshold <= max_level <= 3` for 2-bit
            // levels, and bits at and above `count` in `bit0` and `bit1` are zero.
            let mask_for = |threshold: u8| match threshold {
                1 => bit0 | bit1,
                2 => bit1,
                3 => bit0 & bit1,
                _ => 0,
            };
            for (ancestor, cursor) in inline.iter_mut().zip(cursors.iter_mut()) {
                let mask = mask_for(ancestor.threshold);
                cursor.push_word(ancestor.bitmap, mask, count);
                ancestor.null_count += count - mask.count_ones();
            }
            if !overflow.is_empty() {
                for ancestor in overflow {
                    let mask = mask_for(ancestor.threshold);
                    write_word_bits(ancestor.bitmap, bit_offset, mask, count);
                    ancestor.null_count += count - mask.count_ones();
                }
            }
        }
        LevelRun::Values(levels) => {
            debug_assert!((1..=64).contains(&levels.len()));
            let count = u32::try_from(levels.len()).unwrap_or(0);
            if let Ok(full) = <&[u8; 64]>::try_from(levels) {
                for (ancestor, cursor) in inline.iter_mut().zip(cursors.iter_mut()) {
                    let mask = levels_ge_mask_64(full, ancestor.threshold);
                    cursor.push_word(ancestor.bitmap, mask, 64);
                    ancestor.null_count += 64 - mask.count_ones();
                }
                if !overflow.is_empty() {
                    for ancestor in overflow {
                        let mask = levels_ge_mask_64(full, ancestor.threshold);
                        write_word_bits(ancestor.bitmap, bit_offset, mask, 64);
                        ancestor.null_count += 64 - mask.count_ones();
                    }
                }
            } else {
                for (ancestor, cursor) in inline.iter_mut().zip(cursors.iter_mut()) {
                    let mask = levels_ge_mask_tail(levels, ancestor.threshold);
                    cursor.push_word(ancestor.bitmap, mask, count);
                    ancestor.null_count += count - mask.count_ones();
                }
                if !overflow.is_empty() {
                    for ancestor in overflow {
                        let mask = levels_ge_mask_tail(levels, ancestor.threshold);
                        write_word_bits(ancestor.bitmap, bit_offset, mask, count);
                        ancestor.null_count += count - mask.count_ones();
                    }
                }
            }
        }
    }
}

/// Decodes multi-bit definition levels (`definition_level_max >= 2`) for `row_count` rows
/// into `validity` and any requested `ancestors`.
///
/// Kept out of line so the 64-byte unpack buffer and multi-bit loops do not inflate
/// [`ReadyPage::decode_rows`] for flat columns.
#[inline(never)]
fn decode_multi_levels<'a>(
    decoder: &mut LevelRleDecoder,
    levels: &[u8],
    validity: Option<&'a mut [u8]>,
    ancestors: &mut [AncestorValidity<'_>],
    bit_offset: usize,
    row_count: u32,
) -> Result<RowValidity<'a>, DecodeError> {
    let Some(validity) = validity else {
        return Err(DecodeError::ValidityMissing);
    };
    let valid_count = if ancestors.is_empty() {
        decoder.decode_leaf(levels, validity, bit_offset, row_count)?
    } else {
        let inline_count = ancestors.len().min(INLINE_ANCESTOR_CURSORS);
        let mut cursors = [BitCursor::default(); INLINE_ANCESTOR_CURSORS];
        for (cursor, ancestor) in cursors[..inline_count].iter_mut().zip(ancestors.iter()) {
            *cursor = BitCursor::new(ancestor.bitmap, bit_offset);
        }
        let valid =
            decoder.decode_with_runs(levels, validity, bit_offset, row_count, |offset, run| {
                apply_level_run_to_ancestors(
                    ancestors,
                    &mut cursors[..inline_count],
                    bit_offset + offset as usize,
                    run,
                );
            })?;
        for (cursor, ancestor) in cursors[..inline_count].iter().zip(ancestors.iter_mut()) {
            cursor.finish(ancestor.bitmap);
        }
        valid
    };
    Ok(RowValidity::Mixed(ValidityWindow {
        bytes: validity,
        bit_offset,
        valid_count,
    }))
}

/// Decodes the levels of the next `row_count` rows into `validity`, if there is one, and
/// fills any requested `ancestors` validity bitmaps in the same pass.
///
/// This is the one place levels become validity bits, for every value kind and encoding.
fn decode_levels<'a>(
    levels_state: &mut PageLevels,
    levels: &[u8],
    validity: Option<&'a mut [u8]>,
    ancestors: &mut [AncestorValidity<'_>],
    bit_offset: usize,
    row_count: u32,
) -> Result<RowValidity<'a>, DecodeError> {
    match levels_state {
        PageLevels::AllValid => {
            if let Some(validity) = validity {
                fill_bits(validity, bit_offset, row_count as usize, true);
            }
            for ancestor in ancestors {
                fill_bits(ancestor.bitmap, bit_offset, row_count as usize, true);
            }
            Ok(RowValidity::AllValid)
        }
        PageLevels::AllNull { level } => {
            if let Some(validity) = validity {
                fill_bits(validity, bit_offset, row_count as usize, false);
            }
            for ancestor in ancestors {
                let is_valid = *level >= ancestor.threshold;
                fill_bits(ancestor.bitmap, bit_offset, row_count as usize, is_valid);
                if !is_valid {
                    ancestor.null_count += row_count;
                }
            }
            Ok(RowValidity::AllNull)
        }
        PageLevels::BitMixed(decoder) => {
            // Only a nullable column's page has levels, and `read` hands every nullable
            // column a bitmap, so this is not reached; it is an error, not a panic.
            let Some(validity) = validity else {
                return Err(DecodeError::ValidityMissing);
            };
            let valid_count = decoder.decode_bits(levels, validity, bit_offset, row_count)?;
            if !ancestors.is_empty() {
                // `definition_level_max == 1`, so every validated ancestor has
                // `threshold == 1`, matching the leaf validity bits identically.
                let null_count = row_count - valid_count;
                for ancestor in ancestors {
                    copy_bits(
                        Bits {
                            bytes: validity,
                            bit_offset,
                        },
                        BitsMut {
                            bytes: ancestor.bitmap,
                            bit_offset,
                        },
                        row_count as usize,
                    );
                    ancestor.null_count += null_count;
                }
            }
            Ok(RowValidity::Mixed(ValidityWindow {
                bytes: validity,
                bit_offset,
                valid_count,
            }))
        }
        PageLevels::MultiMixed(decoder) => {
            decode_multi_levels(decoder, levels, validity, ancestors, bit_offset, row_count)
        }
    }
}

/// Passes over the levels of the next `row_count` rows, returning how many are not null.
fn skip_levels(
    levels_state: &mut PageLevels,
    levels: &[u8],
    row_count: u32,
) -> Result<u32, DecodeError> {
    match levels_state {
        PageLevels::AllValid => Ok(row_count),
        PageLevels::AllNull { .. } => Ok(0),
        PageLevels::BitMixed(decoder) => Ok(decoder.skip_bits(levels, row_count)?),
        PageLevels::MultiMixed(decoder) => Ok(decoder.skip_levels(levels, row_count)?),
    }
}

/// Values-section decoding cursor for a [`ReadyPage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValuesState {
    /// PLAIN encoding: dense values consumed (fixed-width values and bits) or bytes
    /// consumed (`BYTE_ARRAY`).
    Plain { cursor: u32 },
    /// Dictionary-encoded indices (`RLE_DICTIONARY` / `PLAIN_DICTIONARY`), and what a
    /// materialized read looks up for them.
    Dictionary {
        rle: RleDecoder,
        values: DictionaryValues,
    },
    /// `BYTE_STREAM_SPLIT` values: dense values consumed.
    ByteStreamSplit(SplitCursor),
    /// `DELTA_BINARY_PACKED` values: the stream's decoder.
    DeltaBinaryPacked(DeltaCursor),
    /// `DELTA_LENGTH_BYTE_ARRAY` values: the section's decoder.
    DeltaLengthByteArray(DeltaLengthCursor),
    /// `DELTA_BYTE_ARRAY` values, what they decode to: the section's decoder and the
    /// value before its next are the reader's ([`DeltaByteArrayState`]).
    DeltaByteArray(DeltaByteArrayValues),
    /// `ALP` `FLOAT` or `DOUBLE` values: the section's decoder.
    Alp(AlpCursor),
    /// `RLE` `BOOLEAN` values: the stream's decoder.
    RleBoolean(RleBooleanCursor),
}

impl ValuesState {
    /// The state at the first value of `values`, the values section of a page of
    /// `page_value_count` rows with `levels`, and the bytes at the front of `values`
    /// that are not values (a dictionary-encoded page's bit width, the length of an `RLE`
    /// stream), which the page's layout then leaves out.
    ///
    /// What each encoding can check of its values before any is read is checked here.
    fn begin(
        encoding: PageEncoding,
        values: &[u8],
        levels: &PageLevels,
        page_value_count: u32,
        delta_byte_array: &mut DeltaByteArrayState,
    ) -> Result<(Self, u32), DecodeError> {
        match encoding {
            PageEncoding::Plain => Ok((Self::Plain { cursor: 0 }, 0)),
            PageEncoding::Dictionary(dictionary_values) => {
                let (rle, prefix_size) = begin_dictionary_indices(values, levels)?;
                let state = Self::Dictionary {
                    rle,
                    values: dictionary_values,
                };
                Ok((state, prefix_size))
            }
            PageEncoding::ByteStreamSplit(split_values) => {
                Ok((Self::ByteStreamSplit(SplitCursor::new(split_values)), 0))
            }
            PageEncoding::DeltaBinaryPacked(value_type) => {
                let delta = DeltaCursor::begin(values, value_type, levels, page_value_count)?;
                Ok((Self::DeltaBinaryPacked(delta), 0))
            }
            PageEncoding::DeltaLengthByteArray(delta_length_values) => {
                let cursor = DeltaLengthCursor::begin(
                    values,
                    delta_length_values,
                    levels,
                    page_value_count,
                )?;
                Ok((Self::DeltaLengthByteArray(cursor), 0))
            }
            PageEncoding::DeltaByteArray(delta_byte_array_values) => {
                delta_byte_array.begin(values, levels, page_value_count)?;
                Ok((Self::DeltaByteArray(delta_byte_array_values), 0))
            }
            PageEncoding::Alp(value_type) => {
                let alp = AlpCursor::begin(values, value_type, levels, page_value_count)?;
                Ok((Self::Alp(alp), 0))
            }
            PageEncoding::RleBoolean => {
                let (rle, prefix_size) = RleBooleanCursor::begin(values, levels, page_value_count)?;
                Ok((Self::RleBoolean(rle), prefix_size))
            }
        }
    }

    /// Checks, at a page's last row, that its rows read all of `values`, the values
    /// section of a page of `page_value_count` rows: each encoding holds its values to
    /// the section's end in its own way. Dictionary indices are not held to it.
    fn check_page_end(
        self,
        stored_form: StoredForm,
        values: &[u8],
        page_value_count: u32,
        delta_byte_array: &DeltaByteArrayState,
    ) -> Result<(), DecodeError> {
        match self {
            Self::Plain { cursor } => {
                check_plain_page_end(cursor, stored_form, values, page_value_count)
            }
            Self::Dictionary { .. } => Ok(()),
            Self::ByteStreamSplit(split) => split.check_page_end(values, page_value_count),
            Self::DeltaBinaryPacked(delta) => delta.check_page_end(values, page_value_count),
            Self::DeltaLengthByteArray(delta_length) => {
                delta_length.check_page_end(values, page_value_count)
            }
            Self::DeltaByteArray(_) => delta_byte_array.check_page_end(values, page_value_count),
            Self::Alp(alp) => alp.check_page_end(values, page_value_count),
            Self::RleBoolean(rle) => rle.check_page_end(values, page_value_count),
        }
    }
}

/// The reader's buffers a data page's values are decoded with, beside the page's own
/// state: what outlives the page.
struct ValuesBuffers<'a> {
    /// A dictionary-encoded page's entries.
    dictionary: &'a DictionaryBuffer,
    /// A `DELTA_BYTE_ARRAY` page's decoder and the value before its next.
    delta_byte_array: &'a mut DeltaByteArrayState,
}

/// A data page whose checksum is verified, levels classified, and bytes ready to decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReadyPage {
    /// Whether the page was decompressed into the reader's scratch. Otherwise it is read
    /// where it is stored, in the caller's bytes.
    in_scratch: bool,
    layout: PageLayout,
    levels: PageLevels,
    values: ValuesState,
}

impl ReadyPage {
    /// A ready PLAIN page, none of it read yet.
    const fn plain(in_scratch: bool, layout: PageLayout, levels: PageLevels) -> Self {
        Self {
            in_scratch,
            layout,
            levels,
            values: ValuesState::Plain { cursor: 0 },
        }
    }

    /// A ready page of `page_value_count` rows over `buf`, its decompressed body.
    fn new(
        in_scratch: bool,
        mut layout: PageLayout,
        levels: PageLevels,
        encoding: PageEncoding,
        buf: &[u8],
        page_value_count: u32,
        delta_byte_array: &mut DeltaByteArrayState,
    ) -> Result<Self, DecodeError> {
        let (values, prefix_size) = ValuesState::begin(
            encoding,
            layout.slices(buf).1,
            &levels,
            page_value_count,
            delta_byte_array,
        )?;
        layout.values_start += prefix_size;
        Ok(Self {
            in_scratch,
            layout,
            levels,
            values,
        })
    }

    /// Decodes `target.row_count` rows from `buf` into `target` (and `ancestors`), fewer
    /// only when byte arrays fill its values.
    fn decode_rows(
        &mut self,
        buf: &[u8],
        decode: Decode,
        mut target: Target<'_>,
        ancestors: &mut [AncestorValidity<'_>],
        buffers: &mut ValuesBuffers<'_>,
        page: PageRows,
    ) -> Result<Step, DecodeError> {
        let (levels, values) = self.layout.slices(buf);
        let row_count = target.row_count;
        let bit_offset = target.bit_offset;
        let levels_before = self.levels;
        let row_validity = decode_levels(
            &mut self.levels,
            levels,
            target.validity.take(),
            ancestors,
            bit_offset,
            row_count,
        )?;
        let step = decode_step_values(
            &mut self.values,
            values,
            decode,
            row_validity,
            target,
            buffers,
            page,
        )?;
        if step.rows < row_count {
            // Byte arrays filled the values buffer: the levels go back to the row that
            // did not fit, where the next read resumes.
            self.levels = levels_before;
            let valid_before = skip_levels(&mut self.levels, levels, step.rows)?;
            debug_assert_eq!(valid_before, step.valid);
            // Roll back ancestor null counts for the uncommitted tail `[step.rows..row_count)`.
            let uncommitted = row_count - step.rows;
            for ancestor in ancestors {
                let tail_valid = count_ones_bits(
                    ancestor.bitmap,
                    bit_offset + step.rows as usize,
                    uncommitted as usize,
                );
                ancestor.null_count -= uncommitted - tail_valid;
            }
        }
        // The page's last row ends its values: bytes or delta values left over are an
        // error, and for split values, levels that disagree with the streams' length. This
        // is the one place that is checked, for every stored form and encoding.
        if step.rows == page.left {
            self.values.check_page_end(
                decode.stored_form(),
                values,
                page.count,
                buffers.delta_byte_array,
            )?;
        }
        Ok(step)
    }

    /// Passes over `count` rows, fewer than the page has left, advancing the levels and
    /// values cursors without writing anything.
    fn skip_rows(
        &mut self,
        buf: &[u8],
        count: u32,
        stored_form: StoredForm,
        page_value_count: u32,
        delta_byte_array: &mut DeltaByteArrayState,
    ) -> Result<(), DecodeError> {
        let (levels, values) = self.layout.slices(buf);
        let values_size = self.layout.values_bytes();
        let valid = skip_levels(&mut self.levels, levels, count)?;
        match (&mut self.values, stored_form) {
            (ValuesState::Plain { cursor }, StoredForm::Fixed(value_width)) => {
                advance_plain_fixed_values(cursor, values, valid, value_width, page_value_count)?;
            }
            (ValuesState::Plain { cursor }, StoredForm::Bits) => {
                advance_plain_bits(cursor, values, valid, page_value_count)?;
            }
            (ValuesState::Plain { cursor }, StoredForm::ByteArray) => {
                let skipped = skip_plain_byte_arrays(&values[*cursor as usize..], valid).map_err(
                    |ByteArrayTruncated| truncated_byte_arrays(page_value_count, values_size),
                )?;
                *cursor += u32::try_from(skipped).unwrap_or(values_size - *cursor);
            }
            (ValuesState::Dictionary { rle, .. }, _) => rle.skip(values, valid)?,
            (ValuesState::ByteStreamSplit(split), _) => {
                split.skip(values, valid, page_value_count)?;
            }
            (ValuesState::DeltaBinaryPacked(delta), _) => delta.skip(values, valid)?,
            (ValuesState::DeltaLengthByteArray(delta_length), _) => {
                delta_length.skip(values, valid)?;
            }
            (ValuesState::DeltaByteArray(delta_byte_array_values), _) => {
                delta_byte_array.skip(values, *delta_byte_array_values, valid)?;
            }
            (ValuesState::Alp(alp), _) => alp.skip(values, valid)?,
            (ValuesState::RleBoolean(rle), _) => rle.skip(values, valid)?,
        }
        Ok(())
    }
}

/// Decodes the values of one step's rows, whose validity is `row_validity`, from
/// `values`, the page's values section, into `target`: the one `match` a step on how the
/// page encodes its values. What each encoding writes was settled when the page's header
/// was parsed, against the chunk's values, so no arm here can be handed values it does
/// not hold.
fn decode_step_values(
    values_state: &mut ValuesState,
    values: &[u8],
    decode: Decode,
    row_validity: RowValidity<'_>,
    target: Target<'_>,
    buffers: &mut ValuesBuffers<'_>,
    page: PageRows,
) -> Result<Step, DecodeError> {
    // Only a dictionary-encoded page is read as codes: the reader's `page_begin` turns
    // away every other data page of a chunk read as them.
    debug_assert!(decode.codes.is_none() || matches!(values_state, ValuesState::Dictionary { .. }));
    match values_state {
        ValuesState::Plain { cursor } => {
            decode_plain_step(cursor, values, decode.values, row_validity, target, page)
        }
        ValuesState::Dictionary {
            rle,
            values: dictionary_values,
        } => {
            let output = DictionaryOutput::new(*dictionary_values, decode.codes);
            let dictionary = buffers.dictionary;
            decode_dictionary_step(rle, values, dictionary, output, row_validity, target)
        }
        ValuesState::ByteStreamSplit(split) => {
            split.decode_step(values, row_validity, target, page.count)
        }
        ValuesState::DeltaBinaryPacked(delta) => delta.decode_step(values, row_validity, target),
        ValuesState::DeltaLengthByteArray(delta_length) => {
            delta_length.decode_step(values, row_validity, target)
        }
        ValuesState::DeltaByteArray(delta_byte_array_values) => buffers
            .delta_byte_array
            .decode_step(values, *delta_byte_array_values, row_validity, target),
        ValuesState::Alp(alp) => alp.decode_step(values, row_validity, target),
        ValuesState::RleBoolean(rle) => rle.decode_step(values, row_validity, target),
    }
}

/// A non-empty data page being read or skipped.
///
/// The reader updates its active page in place, batch after batch. The ready state is
/// an `Option` beside the header's facts, not a variant replacing them, so the read loop
/// can prepare a page and keep a reference to it without copying the page out of the
/// reader and back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ActivePage {
    /// Rows in the page (`> 0`).
    value_count: u32,
    /// Rows not yet read or skipped (`1..=value_count` between calls).
    value_count_left: u32,
    /// Rows skipped that `ready`'s cursors have not been moved past yet.
    ///
    /// A skip only counts. The page is prepared, and its cursors catch up, when a read
    /// next needs it, so a page that is skipped through in pieces is never fetched,
    /// checksummed, or decompressed.
    skip_pending: u32,
    /// What the page header says about the body.
    pending: PendingPage,
    /// `None` until a read needs the body: then it is fetched, checksummed, and prepared
    /// once.
    ready: Option<ReadyPage>,
}

// The reader starts one of these a page, in place: its size is the cost of that. The
// largest values state is a `DELTA_LENGTH_BYTE_ARRAY` section's decoder, a delta stream's
// and the offset of its next value, which took it from 176 bytes to 184. A
// `DELTA_BYTE_ARRAY` section's two streams would take it past 240, so that decoder is the
// reader's (`DeltaByteArrayState`).
const _: () = assert!(size_of::<ActivePage>() <= 184);

impl ActivePage {
    /// A page of `value_count` rows, none read yet. Only a dictionary page may have none.
    pub(super) const fn new(value_count: u32, pending: PendingPage) -> Self {
        // A required PLAIN page with nothing to verify or decompress is its values as
        // stored, so it starts ready without a call to prepare it (measured at 12–17% of
        // `int32_small_pages` reads; `docs/perf/column-read.md`).
        let is_stored_values = matches!(pending.format, PageFormat::Required)
            && matches!(pending.encoding, PageEncoding::Plain)
            && pending.codec.is_none()
            && pending.body.crc.is_none();
        let ready = if is_stored_values {
            let layout = PageLayout {
                levels_start: 0,
                values_start: 0,
                values_end: pending.body.size,
            };
            Some(ReadyPage::plain(false, layout, PageLevels::AllValid))
        } else {
            None
        };
        Self {
            value_count,
            value_count_left: value_count,
            skip_pending: 0,
            pending,
            ready,
        }
    }

    /// Rows in the page.
    pub(super) const fn value_count(&self) -> u32 {
        self.value_count
    }

    /// Rows not yet read or skipped.
    pub(super) const fn rows_left(&self) -> u32 {
        self.value_count_left
    }

    /// Passes over `count` rows (`<= rows_left`) without touching the page's body.
    pub(super) const fn skip(&mut self, count: u32) {
        debug_assert!(count <= self.value_count_left);
        self.value_count_left -= count;
        self.skip_pending += count;
    }

    /// Prepares the page ahead of its first read: its body fetched, checksummed, and
    /// decompressed, so that what its header claims is proven before a caller sizes
    /// anything by it.
    ///
    /// Returns `Ok(Some(stop))` when `bytes` does not hold the page's body.
    fn prepare(
        &mut self,
        bytes: ChunkBytes<'_>,
        context: &mut PrepareContext<'_>,
    ) -> Result<Option<Stopped>, ReadError> {
        if self.ready.is_some() {
            return Ok(None);
        }
        match self
            .pending
            .prepare(bytes, self.value_count, context, None)?
        {
            Prepared::Ready(ready) => self.ready = Some(ready),
            // Only a page handed a target to decompress into is written, and this one is
            // handed none: it stays unprepared, and its first read prepares it.
            Prepared::Written => {}
            Prepared::Missing(stop) => return Ok(Some(stop)),
        }
        Ok(None)
    }

    /// Decodes `target.row_count` rows (`1..=rows_left`) into `target` (and `ancestors`),
    /// preparing the page first if no read has needed it yet. Fewer rows are decoded only
    /// when byte arrays fill the target's values.
    ///
    /// Returns `Ok(Err(stop))` when `bytes` does not hold the page's body.
    pub(super) fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        context: &mut PrepareContext<'_>,
        decode: Decode,
        mut target: Target<'_>,
        ancestors: &mut [AncestorValidity<'_>],
        dictionary: &DictionaryBuffer,
    ) -> Result<Result<Step, Stopped>, ReadError> {
        debug_assert!(target.row_count > 0);
        debug_assert!(target.row_count <= self.value_count_left);
        let page_offset = self.pending.body.page_offset;
        let ready = if let Some(ready) = &mut self.ready {
            ready
        } else {
            // A fixed-width batch that takes the page whole can be decompressed into, when
            // its rows are the stored values as they are.
            let is_stored_values =
                decode.codes.is_none() && matches!(decode.values, ValuesDecode::Fixed(_));
            let is_whole_page = target.row_count == self.value_count && is_stored_values;
            let direct = is_whole_page.then_some(&mut target);
            match self
                .pending
                .prepare(bytes, self.value_count, context, direct)?
            {
                Prepared::Ready(ready) => self.ready.insert(ready),
                Prepared::Written => {
                    for ancestor in ancestors {
                        fill_bits(
                            ancestor.bitmap,
                            target.bit_offset,
                            self.value_count as usize,
                            true,
                        );
                    }
                    self.value_count_left = 0;
                    return Ok(Ok(Step {
                        rows: self.value_count,
                        valid: self.value_count,
                        bytes_written: target.values.len(),
                        output_full_needed: None,
                    }));
                }
                Prepared::Missing(stop) => return Ok(Err(stop)),
            }
        };
        let buf = if ready.in_scratch {
            context.scratch.as_slice()
        } else {
            match self.pending.body.fetch(bytes) {
                Some(body) => body,
                None => return Ok(Err(self.pending.body.missing_bytes())),
            }
        };
        if self.skip_pending > 0 {
            ready
                .skip_rows(
                    buf,
                    self.skip_pending,
                    context.stored_form,
                    self.value_count,
                    context.delta_byte_array,
                )
                .map_err(|err| err.into_read_error(page_offset))?;
            self.skip_pending = 0;
        }
        let page = PageRows {
            count: self.value_count,
            left: self.value_count_left,
        };
        let mut buffers = ValuesBuffers {
            dictionary,
            delta_byte_array: context.delta_byte_array,
        };
        let step = ready
            .decode_rows(buf, decode, target, ancestors, &mut buffers, page)
            .map_err(|err| err.into_read_error(page_offset))?;
        self.value_count_left -= step.rows;
        Ok(Ok(step))
    }
}

/// Lifecycle state of the chunk's dictionary page on [`ColumnReader`](super::ColumnReader).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum DictionaryState {
    /// No dictionary page has been seen in this chunk yet.
    #[default]
    None,
    /// The dictionary page's header was read: a read loads the page before it prepares a
    /// data page, and `read_dictionary` reads its entries out, as a required PLAIN page,
    /// across calls.
    Pending(ActivePage),
    /// The dictionary is loaded into `ColumnReader::dictionary`, or in dictionary-codes
    /// mode was read out by `read_dictionary`.
    Ready { entry_count: u32 },
}

impl DictionaryState {
    /// Number of entries in the chunk's dictionary once its header has been read.
    pub(super) const fn entry_count(self) -> Option<u32> {
        match self {
            Self::None => None,
            Self::Pending(page) => Some(page.value_count()),
            Self::Ready { entry_count } => Some(entry_count),
        }
    }
}

/// Reads the dictionary page `page` into `dictionary`, as the required PLAIN page it is,
/// through the same [`ActivePage::read`] as a data page.
///
/// Returns `Ok(Some(stop))` if `bytes` does not hold the page's body. The storage holds
/// every entry, so the read never stops for room. A compressed page decompresses through
/// `context.scratch`, which no page is using: a page is prepared only by a read, and a
/// read loads the dictionary first.
pub(super) fn load_dictionary_page(
    dictionary: &mut DictionaryBuffer,
    mut page: ActivePage,
    bytes: ChunkBytes<'_>,
    values_decode: ValuesDecode,
    context: &mut PrepareContext<'_>,
) -> Result<Option<Stopped>, ReadError> {
    // The entries are the chunk's values, whatever a read of its rows writes.
    let decode = Decode {
        values: values_decode,
        codes: None,
    };
    let entry_count = page.value_count();
    // The entry count comes from the header, so the header alone must not size an
    // allocation larger than the page it describes.
    if entry_count > 0 {
        let stop = match decode.values {
            // A converted entry can be 32 times as wide as its stored bytes (a decimal
            // stored in 1 byte), and a compressed page's stored bytes say nothing of
            // how many entries it holds. The page is prepared first, so the entries
            // are allocated only for bytes that were really decompressed.
            ValuesDecode::Converted(_) => page.prepare(bytes, context)?,
            // Entries as wide as they are stored take no more than the page's
            // decompressed size, which the scratch is sized by too.
            ValuesDecode::Fixed(_) | ValuesDecode::Bits | ValuesDecode::ByteArray { .. } => {
                match page.pending.body.fetch(bytes) {
                    Some(_) => None,
                    None => Some(page.pending.body.missing_bytes()),
                }
            }
        };
        if let Some(stop) = stop {
            return Ok(Some(stop));
        }
    }
    let values_layout = decode.values_layout();
    // A PLAIN page looks nothing up, so it is handed an empty dictionary.
    let empty_dict = DictionaryBuffer::default();
    match values_layout {
        ValuesLayout::Fixed {
            value_size: row_size,
        } => {
            let values_buf = dictionary.prepare_fixed(entry_count, row_size);
            if entry_count > 0 {
                let target = Target {
                    values: values_buf,
                    offsets: &mut [],
                    validity: None,
                    bit_offset: 0,
                    base_offset: 0,
                    row_count: entry_count,
                };
                let step = match page.read(bytes, context, decode, target, &mut [], &empty_dict)? {
                    Ok(step) => step,
                    Err(stop) => return Ok(Some(stop)),
                };
                debug_assert_eq!(step.rows, entry_count);
                debug_assert!(step.output_full_needed.is_none());
            }
            dictionary.finish_fixed(entry_count);
        }
        ValuesLayout::Variable => {
            let uncompressed_size = page.pending.uncompressed_size;
            let (values_buf, offsets_buf) =
                dictionary.prepare_byte_arrays(uncompressed_size, entry_count);
            let bytes_written = if entry_count > 0 {
                let target = Target {
                    values: values_buf,
                    offsets: offsets_buf,
                    validity: None,
                    bit_offset: 0,
                    base_offset: 0,
                    row_count: entry_count,
                };
                let step = match page.read(bytes, context, decode, target, &mut [], &empty_dict)? {
                    Ok(step) => step,
                    Err(stop) => return Ok(Some(stop)),
                };
                debug_assert_eq!(step.rows, entry_count);
                debug_assert!(step.output_full_needed.is_none());
                step.bytes_written
            } else {
                0
            };
            dictionary.finish_byte_arrays(entry_count, bytes_written);
        }
        // `parse_page_header` turns away a dictionary page in a chunk of bits, so this
        // is not reached; it is the same error, not a panic.
        ValuesLayout::Bitmap => {
            return Err(ReadError::UnexpectedDictionary {
                offset: page.pending.body.page_offset,
            });
        }
    }
    Ok(None)
}
