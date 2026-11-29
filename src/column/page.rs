//! One data page: its stored body, preparing it once, and decoding or passing over its
//! rows.

use std::ops::Range;

use super::chunk::{CodeWidth, ValueKind, ValueWidth};
use super::dictionary::{
    DictionaryBuffer, decode_dict_byte_arrays, decode_dict_code_rows, decode_dict_fixed_rows,
};
use super::errors::{PageDecodeError, ReadError};
use super::framing::{
    PageEncoding, PageFormat, PageLayout, classify_levels, frame_v1_nullable_body,
};
use super::output::{ChunkBytes, Stopped};
use crate::kernel::{
    ByteArrayTruncated, PageLevels, RleDecoder, ValidityWindow, decode_plain_byte_arrays,
    fill_bits, fill_offsets, skip_plain_byte_arrays, spread_offsets_in_place, spread_values,
    validate_utf8_byte_arrays,
};
use crate::page::{Codec, Codecs, PageError, verify_checksum};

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
    pub(super) fn fetch_and_verify(
        self,
        bytes: ChunkBytes<'_>,
    ) -> Result<Option<&[u8]>, ReadError> {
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

/// What a chunk's pages share, and the reader's reusable buffers for preparing one.
pub(super) struct PrepareContext<'a> {
    pub(super) value_kind: ValueKind,
    pub(super) codecs: &'a mut Codecs,
    pub(super) scratch: &'a mut Vec<u8>,
}

/// Decompresses `src` into exactly `dst`.
///
/// A section with no bytes on either side is left alone: codecs reject empty input, and a
/// page of nothing but nulls stores no values.
pub(super) fn decompress_section(
    codecs: &mut Codecs,
    codec: Codec,
    src: &[u8],
    dst: &mut [u8],
) -> Result<(), PageError> {
    if src.is_empty() && dst.is_empty() {
        return Ok(());
    }
    codecs.decompress(codec, src, dst)
}

/// Ensures `scratch` is at least `size` bytes long and returns `&mut scratch[..size]`.
pub(super) fn ensure_scratch(scratch: &mut Vec<u8>, size: usize) -> &mut [u8] {
    if scratch.len() < size {
        scratch.resize(size, 0);
    }
    &mut scratch[..size]
}

/// What a read turns a page's values into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Decode {
    /// Fixed-width values, PLAIN or looked up in the dictionary.
    Fixed(ValueWidth),
    /// The dictionary indices themselves, as narrow unsigned codes.
    Codes {
        /// Entries in the chunk's dictionary: every code must be below it.
        dictionary_value_count: u32,
        code_width: CodeWidth,
    },
    /// Byte arrays, PLAIN or looked up in the dictionary, as Arrow offsets and bytes.
    ByteArray { validate_utf8: bool },
}

impl Decode {
    /// Bytes each row takes in the values buffer, or `None` for byte arrays, whose rows
    /// vary.
    pub(super) const fn row_size(self) -> Option<u32> {
        match self {
            Self::Fixed(value_width) => Some(value_width.bytes()),
            Self::Codes { code_width, .. } => Some(code_width.bytes()),
            Self::ByteArray { .. } => None,
        }
    }
}

/// The caller's buffers for the rows of one decode step.
pub(super) struct Target<'a> {
    /// For fixed-width values and codes, exactly the step's rows. For byte arrays, all
    /// the room left for string bytes.
    pub(super) values: &'a mut [u8],
    /// For byte arrays, four bytes per row of the step. Empty otherwise.
    pub(super) offsets: &'a mut [u8],
    /// The validity bitmap of a nullable column.
    pub(super) validity: Option<&'a mut [u8]>,
    /// The bit of `validity` that is the step's first row.
    pub(super) bit_offset: usize,
    /// For byte arrays, the offset the first byte of `values` has.
    pub(super) base_offset: u32,
    pub(super) row_count: u32,
}

/// How far one decode step got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Step {
    /// Rows written, fewer than asked for only when byte arrays filled the values buffer.
    pub(super) rows: u32,
    /// How many of `rows` are not null.
    pub(super) valid: u32,
    /// Bytes written into the values buffer.
    pub(super) bytes_written: usize,
    /// When the values buffer filled, the [`Stopped::OutputFull`] hint.
    pub(super) output_full_needed: Option<u32>,
}

/// The dense (non-null) byte arrays one step decoded, with their ending offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DenseByteArrays {
    /// Values decoded, fewer than asked for only when the values buffer filled.
    pub(super) count: u32,
    /// String bytes written.
    pub(super) bytes_written: usize,
    /// When the values buffer filled, the [`Stopped::OutputFull`] hint.
    pub(super) output_full_needed: Option<u32>,
}

/// The validity of the rows of one decode step, after their levels were decoded into the
/// caller's bitmap.
#[derive(Debug, Clone, Copy)]
pub(super) enum RowValidity<'a> {
    /// The page has no nulls.
    AllValid,
    /// The page has nothing but nulls.
    AllNull,
    /// The page mixes both; the step's rows may still be all of one kind.
    Mixed(ValidityWindow<'a>),
}

impl RowValidity<'_> {
    /// How many of a step's `row_count` rows are not null.
    pub(super) const fn valid_count(&self, row_count: u32) -> u32 {
        match self {
            Self::AllValid => row_count,
            Self::AllNull => 0,
            Self::Mixed(window) => window.valid_count,
        }
    }
}

/// Decodes the levels of the next `row_count` rows into `validity`, if there is one.
///
/// This is the one place levels become validity bits, for every value kind and encoding.
fn decode_levels<'a>(
    levels_state: &mut PageLevels,
    levels: &[u8],
    validity: Option<&'a mut [u8]>,
    bit_offset: usize,
    row_count: u32,
) -> Result<RowValidity<'a>, PageDecodeError> {
    match levels_state {
        PageLevels::AllValid => {
            if let Some(validity) = validity {
                fill_bits(validity, bit_offset, row_count as usize, true);
            }
            Ok(RowValidity::AllValid)
        }
        PageLevels::AllNull => {
            if let Some(validity) = validity {
                fill_bits(validity, bit_offset, row_count as usize, false);
            }
            Ok(RowValidity::AllNull)
        }
        PageLevels::Mixed(decoder) => {
            // Only a nullable column's page has levels, and `read` hands every nullable
            // column a bitmap, so this is not reached; it is an error, not a panic.
            let Some(validity) = validity else {
                return Err(PageDecodeError::ValidityMissing);
            };
            let valid_count = decoder.decode_validity(levels, validity, bit_offset, row_count)?;
            Ok(RowValidity::Mixed(ValidityWindow {
                bytes: validity,
                bit_offset,
                valid_count,
            }))
        }
    }
}

/// Passes over the levels of the next `row_count` rows, returning how many are not null.
fn skip_levels(
    levels_state: &mut PageLevels,
    levels: &[u8],
    row_count: u32,
) -> Result<u32, PageDecodeError> {
    match levels_state {
        PageLevels::AllValid => Ok(row_count),
        PageLevels::AllNull => Ok(0),
        PageLevels::Mixed(decoder) => Ok(decoder.skip_validity(levels, row_count)?),
    }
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
    /// Values encoding (`Plain` or `Dictionary`).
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
    ) -> Result<Prepared, PageDecodeError> {
        // A required page is values alone, and a V2 page stores its levels uncompressed
        // ahead of its values. A V1 nullable page compresses both together.
        let (levels_size, levels) = match self.format {
            PageFormat::V1Nullable => {
                return self.prepare_v1_nullable(body, value_count, context);
            }
            PageFormat::Required => (0, PageLevels::AllValid),
            PageFormat::V2Nullable { def_levels_size } => {
                let levels = classify_levels(
                    &body[..def_levels_size as usize],
                    self.uncompressed_size - def_levels_size,
                    value_count,
                    context.value_kind,
                    self.encoding,
                )?;
                (def_levels_size, levels)
            }
        };
        let layout = PageLayout {
            levels_start: 0,
            values_start: levels_size,
            values_end: self.uncompressed_size,
        };
        let Some(codec) = self.codec else {
            return ReadyPage::new(false, layout, levels, self.encoding, body).map(Prepared::Ready);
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
        ReadyPage::new(true, layout, levels, self.encoding, scratch).map(Prepared::Ready)
    }

    /// Prepares a V1 nullable page, whose levels are found only once the body is
    /// decompressed.
    fn prepare_v1_nullable(
        self,
        body: &[u8],
        value_count: u32,
        context: &mut PrepareContext<'_>,
    ) -> Result<Prepared, PageDecodeError> {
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
            layout.values_bytes(),
            value_count,
            context.value_kind,
            self.encoding,
        )?;
        let in_scratch = self.codec.is_some();
        ReadyPage::new(in_scratch, layout, levels, self.encoding, buf).map(Prepared::Ready)
    }
}

/// Values-section decoding cursor for a [`ReadyPage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValuesState {
    /// PLAIN encoding: dense values consumed (fixed-width) or bytes consumed (`BYTE_ARRAY`).
    Plain { cursor: u32 },
    /// Dictionary-encoded indices (`RLE_DICTIONARY` / `PLAIN_DICTIONARY`).
    Dictionary { rle: RleDecoder },
}

/// The rows of the page a step decodes from.
#[derive(Debug, Clone, Copy)]
struct PageRows {
    /// Rows in the page.
    count: u32,
    /// Rows not yet read or skipped, the step's included.
    left: u32,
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

    /// A ready page over `buf`, its decompressed body.
    ///
    /// The values of a dictionary-encoded page begin with one byte, the bit width of its
    /// indices, which is taken off `layout`'s values here.
    fn new(
        in_scratch: bool,
        mut layout: PageLayout,
        levels: PageLevels,
        encoding: PageEncoding,
        buf: &[u8],
    ) -> Result<Self, PageDecodeError> {
        let values = match encoding {
            PageEncoding::Plain => return Ok(Self::plain(in_scratch, layout, levels)),
            PageEncoding::Dictionary => {
                let bit_width = match (levels, layout.slices(buf).1.first()) {
                    // A page of nothing but nulls reads no index, and may or may not store
                    // a bit width. A page with no values section has no index to read
                    // either, which its levels may yet contradict: this decoder then
                    // reports the end of its input at the first index asked for.
                    (PageLevels::AllNull, _) | (_, None) => 1,
                    (PageLevels::AllValid | PageLevels::Mixed(_), Some(&bit_width)) => {
                        layout.values_start += 1;
                        bit_width
                    }
                };
                ValuesState::Dictionary {
                    rle: RleDecoder::new(bit_width)?,
                }
            }
        };
        Ok(Self {
            in_scratch,
            layout,
            levels,
            values,
        })
    }

    /// Decodes `target.row_count` rows from `buf` into `target`, fewer only when byte
    /// arrays fill its values.
    fn decode_rows(
        &mut self,
        buf: &[u8],
        decode: Decode,
        target: Target<'_>,
        dictionary: &DictionaryBuffer,
        page: PageRows,
    ) -> Result<Step, PageDecodeError> {
        let (levels, values) = self.layout.slices(buf);
        let Target {
            values: dst_values,
            offsets: dst_offsets,
            validity,
            bit_offset,
            base_offset,
            row_count,
        } = target;
        let levels_before = self.levels;
        let row_validity =
            decode_levels(&mut self.levels, levels, validity, bit_offset, row_count)?;
        let whole_step = Step {
            rows: row_count,
            valid: row_validity.valid_count(row_count),
            bytes_written: dst_values.len(),
            output_full_needed: None,
        };
        let step = match (decode, &mut self.values) {
            (Decode::Fixed(value_width), ValuesState::Plain { cursor }) => {
                decode_plain_fixed_rows(
                    cursor,
                    values,
                    value_width,
                    row_validity,
                    dst_values,
                    page,
                )?;
                whole_step
            }
            (Decode::Fixed(value_width), ValuesState::Dictionary { rle }) => {
                decode_dict_fixed_rows(
                    rle,
                    values,
                    dictionary,
                    value_width,
                    row_validity,
                    dst_values,
                )?;
                whole_step
            }
            (
                Decode::Codes {
                    dictionary_value_count,
                    code_width,
                },
                ValuesState::Dictionary { rle },
            ) => {
                decode_dict_code_rows(
                    rle,
                    values,
                    dictionary_value_count,
                    code_width,
                    row_validity,
                    dst_values,
                )?;
                whole_step
            }
            // `page_begin` turns away a PLAIN page in a chunk read as codes, so this is
            // not reached; it is the same error, not a panic.
            (Decode::Codes { .. }, ValuesState::Plain { .. }) => {
                return Err(PageDecodeError::Page(PageError::DictionaryFallback));
            }
            (Decode::ByteArray { validate_utf8 }, values_state) => decode_byte_array_rows(
                values_state,
                values,
                dictionary,
                row_validity,
                ByteArrayOutput {
                    values: dst_values,
                    offsets: dst_offsets,
                    base_offset,
                    validate_utf8,
                },
                page,
            )?,
        };
        if step.rows < row_count {
            // Byte arrays filled the values buffer: the levels go back to the row that
            // did not fit, where the next read resumes.
            self.levels = levels_before;
            let valid_before = skip_levels(&mut self.levels, levels, step.rows)?;
            debug_assert_eq!(valid_before, step.valid);
        }
        Ok(step)
    }

    /// Passes over `count` rows, fewer than the page has left, advancing the levels and
    /// values cursors without writing anything.
    fn skip_rows(
        &mut self,
        buf: &[u8],
        count: u32,
        value_kind: ValueKind,
        page_value_count: u32,
    ) -> Result<(), PageDecodeError> {
        let (levels, values) = self.layout.slices(buf);
        let values_size = self.layout.values_bytes();
        let valid = skip_levels(&mut self.levels, levels, count)?;
        match (&mut self.values, value_kind) {
            (ValuesState::Plain { cursor }, ValueKind::Fixed(value_width)) => {
                advance_plain_fixed_values(cursor, values, valid, value_width, page_value_count)?;
            }
            (ValuesState::Plain { cursor }, ValueKind::ByteArray) => {
                let skipped = skip_plain_byte_arrays(&values[*cursor as usize..], valid).map_err(
                    |ByteArrayTruncated| truncated_byte_arrays(page_value_count, values_size),
                )?;
                *cursor += u32::try_from(skipped).unwrap_or(values_size - *cursor);
            }
            (ValuesState::Dictionary { rle }, _) => rle.skip(values, valid)?,
        }
        Ok(())
    }
}

/// Decodes one step's PLAIN fixed-width rows from `values`, the page's dense values, into
/// `dst`: a copy when the rows have no nulls, a spread over the null rows otherwise.
fn decode_plain_fixed_rows(
    cursor: &mut u32,
    values: &[u8],
    value_width: ValueWidth,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
    page: PageRows,
) -> Result<(), PageError> {
    let row_count = dst.len() / value_width.bytes_usize();
    let valid_count = row_validity.valid_count(u32::try_from(row_count).unwrap_or(u32::MAX));
    let dense_range =
        advance_plain_fixed_values(cursor, values, valid_count, value_width, page.count)?;
    let is_page_end = row_count == page.left as usize;
    if is_page_end && dense_range.end != values.len() {
        return Err(PageError::ValuesSize {
            values: page.count,
            expected: dense_range.end as u64,
            found: u32::try_from(values.len()).unwrap_or(u32::MAX),
        });
    }
    let dense = &values[dense_range];
    match row_validity {
        RowValidity::AllValid => dst.copy_from_slice(dense),
        RowValidity::AllNull => {}
        RowValidity::Mixed(window) => match value_width {
            ValueWidth::Four => spread_values::<4>(
                dense,
                window.bytes,
                window.bit_offset,
                dst,
                row_count,
                valid_count as usize,
            ),
            ValueWidth::Eight => spread_values::<8>(
                dense,
                window.bytes,
                window.bit_offset,
                dst,
                row_count,
                valid_count as usize,
            ),
        },
    }
    Ok(())
}

/// The caller's buffers for one step's byte arrays.
struct ByteArrayOutput<'a> {
    /// All the room left for string bytes.
    values: &'a mut [u8],
    /// Four bytes per row of the step.
    offsets: &'a mut [u8],
    /// The offset the first byte of `values` has.
    base_offset: u32,
    validate_utf8: bool,
}

/// Decodes one step's byte arrays, PLAIN or looked up in the dictionary, stopping at the
/// row whose bytes do not fit in `output.values`.
///
/// The dense (non-null) values are decoded first, with their offsets written to the tail
/// of the step's offsets, and the offsets are then spread over the null rows in place.
fn decode_byte_array_rows(
    values_state: &mut ValuesState,
    values: &[u8],
    dictionary: &DictionaryBuffer,
    row_validity: RowValidity<'_>,
    output: ByteArrayOutput<'_>,
    page: PageRows,
) -> Result<Step, PageDecodeError> {
    let ByteArrayOutput {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
        validate_utf8,
    } = output;
    let row_count = u32::try_from(dst_offsets.len() / 4).unwrap_or(u32::MAX);
    let valid_count = row_validity.valid_count(row_count);
    let dense_start = (row_count - valid_count) as usize * 4;
    let dense_offsets = &mut dst_offsets[dense_start..];
    let dense = match values_state {
        ValuesState::Dictionary { rle } => decode_dict_byte_arrays(
            rle,
            values,
            dictionary,
            dst_values,
            dense_offsets,
            base_offset,
            valid_count,
        )?,
        ValuesState::Plain { cursor } => {
            let values_size = u32::try_from(values.len()).unwrap_or(u32::MAX);
            let decoded = decode_plain_byte_arrays(
                &values[*cursor as usize..],
                dst_values,
                dense_offsets,
                base_offset,
                valid_count,
            )
            .map_err(|ByteArrayTruncated| truncated_byte_arrays(page.count, values_size))?;
            *cursor += u32::try_from(decoded.src_consumed).unwrap_or(values_size - *cursor);
            let is_page_end = row_count == page.left && decoded.rows == valid_count;
            if is_page_end && *cursor != values_size {
                return Err(PageDecodeError::Page(PageError::ValuesSize {
                    values: page.count,
                    expected: u64::from(*cursor),
                    found: values_size,
                }));
            }
            if validate_utf8
                && !validate_utf8_byte_arrays(
                    &dst_values[..decoded.dst_written],
                    &dense_offsets[..decoded.rows as usize * 4],
                    base_offset,
                )
            {
                return Err(PageDecodeError::InvalidUtf8);
            }
            // The values still to come in the page, as far as this step knows: the hint
            // for a full buffer takes their length prefixes off the bytes left.
            let values_left_min = match row_validity {
                RowValidity::AllValid => page.left,
                RowValidity::AllNull | RowValidity::Mixed(_) => valid_count,
            };
            DenseByteArrays {
                count: decoded.rows,
                bytes_written: decoded.dst_written,
                output_full_needed: decoded.next_value_size.map(|next_value_size| {
                    (values_size - *cursor)
                        .saturating_sub((values_left_min - decoded.rows).saturating_mul(4))
                        .max(next_value_size)
                }),
            }
        }
    };
    let rows = match row_validity {
        RowValidity::AllValid => dense.count,
        RowValidity::AllNull => {
            fill_offsets(dst_offsets, base_offset);
            row_count
        }
        RowValidity::Mixed(window) => {
            spread_offsets_in_place(dst_offsets, window, dense.count, base_offset)
        }
    };
    Ok(Step {
        rows,
        valid: dense.count,
        bytes_written: dense.bytes_written,
        output_full_needed: dense.output_full_needed,
    })
}

/// Advances `cursor` past `valid` fixed-width values and returns the bytes they take in
/// `values`, the page's dense values.
fn advance_plain_fixed_values(
    cursor: &mut u32,
    values: &[u8],
    valid: u32,
    value_width: ValueWidth,
    page_value_count: u32,
) -> Result<Range<usize>, PageError> {
    let width = value_width.bytes_usize();
    let start = *cursor as usize * width;
    let end = start + valid as usize * width;
    if end > values.len() {
        return Err(PageError::ValuesSize {
            values: page_value_count,
            expected: end as u64,
            found: u32::try_from(values.len()).unwrap_or(u32::MAX),
        });
    }
    *cursor += valid;
    Ok(start..end)
}

/// The page error for PLAIN byte arrays that end inside a value.
const fn truncated_byte_arrays(page_value_count: u32, values_size: u32) -> PageDecodeError {
    PageDecodeError::Page(PageError::ValuesSize {
        values: page_value_count,
        expected: values_size as u64 + 1,
        found: values_size,
    })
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

    /// What the page header says about the body.
    pub(super) const fn pending(&self) -> PendingPage {
        self.pending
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

    /// Decodes `target.row_count` rows (`1..=rows_left`) into `target`, preparing the page
    /// first if no read has needed it yet. Fewer rows are decoded only when byte arrays
    /// fill the target's values.
    ///
    /// Returns `Ok(Err(stop))` when `bytes` does not hold the page's body.
    pub(super) fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        context: &mut PrepareContext<'_>,
        decode: Decode,
        mut target: Target<'_>,
        dictionary: &DictionaryBuffer,
    ) -> Result<Result<Step, Stopped>, ReadError> {
        debug_assert!(target.row_count > 0);
        debug_assert!(target.row_count <= self.value_count_left);
        let page_offset = self.pending.body.page_offset;
        let ready = if let Some(ready) = &mut self.ready {
            ready
        } else {
            // A fixed-width batch that takes the page whole can be decompressed into.
            let is_whole_page =
                target.row_count == self.value_count && matches!(decode, Decode::Fixed(_));
            let direct = is_whole_page.then_some(&mut target);
            match self
                .pending
                .prepare(bytes, self.value_count, context, direct)?
            {
                Prepared::Ready(ready) => self.ready.insert(ready),
                Prepared::Written => {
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
                .skip_rows(buf, self.skip_pending, context.value_kind, self.value_count)
                .map_err(|err| err.into_read_error(page_offset))?;
            self.skip_pending = 0;
        }
        let page = PageRows {
            count: self.value_count,
            left: self.value_count_left,
        };
        let step = ready
            .decode_rows(buf, decode, target, dictionary, page)
            .map_err(|err| err.into_read_error(page_offset))?;
        self.value_count_left -= step.rows;
        Ok(Ok(step))
    }
}
