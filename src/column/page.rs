//! Active data-page lifecycle: preparation, checksum verification, row decoding, and
//! intra-page skipping.

use std::ops::Range;

use super::chunk::{ValueKind, ValueWidth};
use super::errors::{PageDecodeError, ReadError};
use super::framing::{
    PageFormat, PageLayout, classify_and_validate_levels, frame_v1_nullable_body,
    validate_nullable_values_bounds,
};
use super::output::{ChunkBytes, Stopped};
use crate::kernel::{
    ByteArrayDecoded, ByteArrayTruncated, PageLevels, ValidityWindow, decode_plain_byte_arrays,
    decode_plain_byte_arrays_nullable, fill_bits, fill_offsets, skip_plain_byte_arrays,
    spread_values, validate_utf8_byte_arrays,
};
use crate::page::{Codec, Codecs, PageError, verify_checksum};

/// Where a prepared page's decoded buffer lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PageStorage {
    /// Uncompressed in the caller's `ChunkBytes` at `offset..offset + size`.
    Bytes { offset: u64, size: u32 },
    /// Decompressed in `ColumnReader::scratch`.
    Scratch,
}

impl PageStorage {
    /// Returns the page's decoded buffer (`ChunkBytes` for uncompressed pages, `scratch`
    /// for decompressed pages), or the missing byte range when a stored page's bytes are
    /// absent from `bytes`.
    fn buffer<'a>(self, bytes: ChunkBytes<'a>, scratch: &'a [u8]) -> Result<&'a [u8], Stopped> {
        match self {
            Self::Bytes { offset, size } => {
                bytes
                    .from(offset)
                    .get(..size as usize)
                    .ok_or_else(|| Stopped::MissingBytes {
                        start: offset,
                        end: offset + u64::from(size),
                    })
            }
            Self::Scratch => Ok(scratch),
        }
    }
}

/// Chunk-level format parameters and reusable decompression resources needed to prepare
/// a pending page.
pub(super) struct PrepareContext<'a> {
    pub(super) value_kind: ValueKind,
    pub(super) codec: Codec,
    pub(super) codecs: &'a mut Codecs,
    pub(super) scratch: &'a mut Vec<u8>,
}

/// Caller's output slice and optional validity bitmap for one fixed-width decode step.
pub(super) struct RowTarget<'a> {
    pub(super) values: &'a mut [u8],
    pub(super) validity: Option<&'a mut [u8]>,
    pub(super) bit_offset: usize,
    pub(super) row_count: u32,
}

/// Caller's output buffers for one `BYTE_ARRAY` decode step.
pub(super) struct ByteArrayTarget<'a> {
    pub(super) values: &'a mut [u8],
    pub(super) offsets: &'a mut [u8],
    pub(super) validity: Option<&'a mut [u8]>,
    pub(super) bit_offset: usize,
    pub(super) base_offset: u32,
    pub(super) row_count: u32,
    pub(super) validate_utf8: bool,
}

/// Result of decoding a slice of rows from a `BYTE_ARRAY` page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ByteArrayStep {
    pub(super) rows: u32,
    pub(super) valid: u32,
    pub(super) bytes_written: usize,
    pub(super) output_full_needed: Option<u32>,
}

/// Outcome of [`PendingPage::prepare_for_read`].
pub(super) enum Prepared {
    /// The page is ready to decode from.
    Ready(ReadyPage),
    /// The whole page was decompressed straight into the direct target.
    Written,
    /// `bytes` does not hold the page's stored body.
    Missing(Stopped),
}

/// A data page whose header is validated, but whose body has not yet been read,
/// checksummed, or decompressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PendingPage {
    /// Byte offset in the file where the page body begins.
    pub(super) body_offset: u64,
    /// Stored byte length of the page body (`header.compressed_size`).
    pub(super) stored_size: u32,
    /// Uncompressed byte length of the page body (`header.uncompressed_size`).
    pub(super) uncompressed_size: u32,
    /// Unverified CRC-32 checksum of the stored page body, if verification is enabled.
    pub(super) crc: Option<u32>,
    /// Whether the page body (or V2 values section) is compressed.
    pub(super) compressed: bool,
    /// On-disk body layout.
    pub(super) format: PageFormat,
}

impl PendingPage {
    /// The [`Stopped::MissingBytes`] range needed to prepare this page.
    fn missing_bytes(self) -> Stopped {
        Stopped::MissingBytes {
            start: self.body_offset,
            end: self.body_offset + u64::from(self.stored_size),
        }
    }

    /// Slices the stored page body from `bytes` and verifies its CRC-32 checksum if
    /// present. Returns `Ok(None)` when `bytes` does not hold the full page body.
    fn fetch_and_verify(
        self,
        bytes: ChunkBytes<'_>,
        offset: u64,
    ) -> Result<Option<&[u8]>, ReadError> {
        let Some(body) = bytes
            .from(self.body_offset)
            .get(..self.stored_size as usize)
        else {
            return Ok(None);
        };
        if let Some(expected) = self.crc {
            verify_checksum(body, expected).map_err(|source| ReadError::Page { offset, source })?;
        }
        Ok(Some(body))
    }

    /// Unpacks a verified page body: required and V2 nullable pages yield their
    /// [`UnpackedValues`] so the caller can decide whether to decompress straight into
    /// the output buffer; V1 nullable pages always decompress (if compressed) and frame
    /// directly into a [`ReadyPage`].
    fn unpack<'a>(
        self,
        body: &'a [u8],
        value_count: u32,
        value_count_left: u32,
        context: &mut PrepareContext<'_>,
    ) -> Result<Unpacked<'a>, PageDecodeError> {
        match self.format {
            PageFormat::Required => Ok(Unpacked::Values(unpack_required(
                body,
                self,
                value_count,
                value_count_left,
                context.value_kind,
            ))),
            PageFormat::V2Nullable { def_levels_size } => {
                debug_assert_eq!(value_count_left, value_count);
                Ok(Unpacked::Values(unpack_v2_nullable(
                    body,
                    self.uncompressed_size,
                    def_levels_size,
                    value_count,
                    context.value_kind,
                )?))
            }
            PageFormat::V1Nullable => {
                debug_assert_eq!(value_count_left, value_count);
                prepare_v1_nullable(body, self, value_count, context).map(Unpacked::Ready)
            }
        }
    }

    /// Fetches, verifies, and prepares this pending page for reading.
    ///
    /// When `direct` is `Some` and the page is a compressed required or V2 all-valid
    /// fixed-width page, decompresses straight into `direct` and returns
    /// [`Prepared::Written`]. Otherwise prepares the page into `ChunkBytes` or
    /// `context.scratch`.
    ///
    /// Kept out of line: it runs once per page, and inlining it into the per-batch
    /// read loop spills that loop's state to the stack (measured: `int32_small_pages`).
    #[inline(never)]
    pub(super) fn prepare_for_read(
        self,
        bytes: ChunkBytes<'_>,
        offset: u64,
        value_count: u32,
        value_count_left: u32,
        context: &mut PrepareContext<'_>,
        direct: Option<RowTarget<'_>>,
    ) -> Result<Prepared, ReadError> {
        let Some(body) = self.fetch_and_verify(bytes, offset)? else {
            return Ok(Prepared::Missing(self.missing_bytes()));
        };
        self.prepare_body_for_read(body, value_count, value_count_left, context, direct)
            .map_err(|err| err.into_read_error(offset))
    }

    /// [`Self::prepare_for_read`] after the body is fetched and verified.
    fn prepare_body_for_read(
        self,
        body: &[u8],
        value_count: u32,
        value_count_left: u32,
        context: &mut PrepareContext<'_>,
        direct: Option<RowTarget<'_>>,
    ) -> Result<Prepared, PageDecodeError> {
        let unpacked = match self.unpack(body, value_count, value_count_left, context)? {
            Unpacked::Ready(ready) => return Ok(Prepared::Ready(ready)),
            Unpacked::Values(unpacked) => unpacked,
        };
        if self.compressed
            && matches!(unpacked.levels, PageLevels::AllValid)
            && let Some(target) = direct
        {
            debug_assert_eq!(target.values.len(), unpacked.values_bytes as usize);
            context
                .codecs
                .decompress(context.codec, unpacked.raw_values, target.values)?;
            if let Some(validity) = target.validity {
                fill_bits(validity, target.bit_offset, target.row_count as usize, true);
            }
            return Ok(Prepared::Written);
        }
        Ok(Prepared::Ready(finalize_unpacked(
            &unpacked, self, context,
        )?))
    }
}

/// A data page whose CRC has been verified, levels classified, and bytes made ready to
/// decode or skip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ReadyPage {
    storage: PageStorage,
    layout: PageLayout,
    levels: PageLevels,
    /// For fixed-width columns: dense values already consumed.
    /// For `BYTE_ARRAY` columns: bytes already consumed from the values section.
    values_cursor: u32,
}

impl ReadyPage {
    /// A required, uncompressed page with no checksum to verify: its stored body is
    /// already the PLAIN values, so it is ready without touching its bytes.
    pub(super) const fn stored_required(body_offset: u64, stored_size: u32) -> Self {
        Self {
            storage: PageStorage::Bytes {
                offset: body_offset,
                size: stored_size,
            },
            layout: PageLayout {
                levels_start: 0,
                values_start: 0,
                values_end: stored_size,
            },
            levels: PageLevels::AllValid,
            values_cursor: 0,
        }
    }

    /// Returns the page's decoded buffer (`ChunkBytes` for uncompressed pages, `scratch`
    /// for decompressed pages), or the missing byte range when a stored page's bytes are
    /// absent from `bytes`.
    pub(super) fn buffer<'a>(
        &self,
        bytes: ChunkBytes<'a>,
        scratch: &'a [u8],
    ) -> Result<&'a [u8], Stopped> {
        self.storage.buffer(bytes, scratch)
    }

    /// Validates and advances `self.values_cursor` by `valid` fixed-width values,
    /// returning the byte range `from..to` consumed from the dense values section.
    fn advance_fixed_values(
        &mut self,
        valid: u32,
        value_width: ValueWidth,
        page_value_count: u32,
        is_page_end: bool,
    ) -> Result<Range<usize>, PageError> {
        let values_total = value_width.values_in(self.layout.values_bytes());
        debug_assert!(self.values_cursor <= values_total);
        let dense_left = values_total - self.values_cursor;
        if valid > dense_left || (is_page_end && valid != dense_left) {
            let expected =
                (u64::from(self.values_cursor) + u64::from(valid)) * u64::from(value_width.bytes());
            return Err(PageError::ValuesSize {
                values: page_value_count,
                expected,
                found: self.layout.values_bytes(),
            });
        }
        let width = value_width.bytes_usize();
        let from = self.values_cursor as usize * width;
        self.values_cursor += valid;
        let to = self.values_cursor as usize * width;
        Ok(from..to)
    }

    /// Decodes `target.row_count` fixed-width rows from `buf` into `target`, advancing
    /// `self` and returning the number of valid (non-null) rows decoded.
    pub(super) fn decode_fixed_rows(
        &mut self,
        buf: &[u8],
        target: RowTarget<'_>,
        value_width: ValueWidth,
        page_value_count: u32,
        is_page_end: bool,
    ) -> Result<u32, PageDecodeError> {
        let (levels, values) = self.layout.slices(buf);
        match &mut self.levels {
            PageLevels::AllValid => {
                if let Some(validity) = target.validity {
                    fill_bits(validity, target.bit_offset, target.row_count as usize, true);
                }
                let row_bytes = target.values.len();
                let from = self.values_cursor as usize * value_width.bytes_usize();
                debug_assert_eq!(
                    row_bytes,
                    target.row_count as usize * value_width.bytes_usize()
                );
                debug_assert!(from + row_bytes <= values.len());
                target
                    .values
                    .copy_from_slice(&values[from..from + row_bytes]);
                self.values_cursor += target.row_count;
                Ok(target.row_count)
            }
            PageLevels::AllNull => {
                if let Some(validity) = target.validity {
                    fill_bits(
                        validity,
                        target.bit_offset,
                        target.row_count as usize,
                        false,
                    );
                }
                Ok(0)
            }
            PageLevels::Mixed(decoder) => {
                let Some(validity) = target.validity else {
                    unreachable!("mixed definition levels require a validity buffer");
                };
                let valid = decoder.decode_validity(
                    levels,
                    validity,
                    target.bit_offset,
                    target.row_count,
                )?;
                let dense_range =
                    self.advance_fixed_values(valid, value_width, page_value_count, is_page_end)?;
                let dense = &values[dense_range];
                match value_width {
                    ValueWidth::Four => spread_values::<4>(
                        dense,
                        validity,
                        target.bit_offset,
                        target.values,
                        target.row_count as usize,
                        valid as usize,
                    ),
                    ValueWidth::Eight => spread_values::<8>(
                        dense,
                        validity,
                        target.bit_offset,
                        target.values,
                        target.row_count as usize,
                        valid as usize,
                    ),
                }
                Ok(valid)
            }
        }
    }

    /// Decodes up to `target.row_count` `BYTE_ARRAY` rows from `buf` into `target`.
    pub(super) fn decode_byte_array_rows(
        &mut self,
        buf: &[u8],
        mut target: ByteArrayTarget<'_>,
        page_value_count: u32,
        page_value_count_left: u32,
        is_page_end: bool,
    ) -> Result<ByteArrayStep, PageDecodeError> {
        if matches!(self.levels, PageLevels::AllNull) {
            fill_offsets(target.offsets, target.base_offset);
            if let Some(validity) = target.validity {
                fill_bits(
                    validity,
                    target.bit_offset,
                    target.row_count as usize,
                    false,
                );
            }
            return Ok(ByteArrayStep {
                rows: target.row_count,
                valid: 0,
                bytes_written: 0,
                output_full_needed: None,
            });
        }

        let (levels, values) = self.layout.slices(buf);
        let remaining_src = &values[self.values_cursor as usize..];
        let values_bytes = self.layout.values_bytes();
        let (batch, remaining_valid_hint) = match &mut self.levels {
            PageLevels::AllValid => {
                let batch = decode_plain_byte_arrays(
                    remaining_src,
                    target.values,
                    target.offsets,
                    target.base_offset,
                    target.row_count,
                )
                .map_err(|ByteArrayTruncated| {
                    truncated_byte_array_error(page_value_count, values_bytes)
                })?;
                if let Some(validity) = target.validity.as_deref_mut() {
                    fill_bits(validity, target.bit_offset, batch.rows as usize, true);
                }
                (batch, page_value_count_left - batch.rows)
            }
            PageLevels::Mixed(decoder) => {
                let Some(validity) = target.validity.as_deref_mut() else {
                    unreachable!("mixed definition levels require a validity buffer");
                };
                let saved_decoder = *decoder;
                let present_count = decoder.decode_validity(
                    levels,
                    validity,
                    target.bit_offset,
                    target.row_count,
                )?;
                let batch = decode_plain_byte_arrays_nullable(
                    remaining_src,
                    ValidityWindow {
                        bytes: validity,
                        bit_offset: target.bit_offset,
                        valid_count: present_count,
                    },
                    target.values,
                    target.offsets,
                    target.base_offset,
                    target.row_count,
                )
                .map_err(|ByteArrayTruncated| {
                    truncated_byte_array_error(page_value_count, values_bytes)
                })?;
                if batch.next_value_size.is_some() {
                    // Rewind the level decoder to the exact row where `values` filled up
                    // so the next `read` call resumes cleanly at that row.
                    *decoder = saved_decoder;
                    if batch.rows > 0 {
                        let rewound_valid = decoder.skip_validity(levels, batch.rows)?;
                        debug_assert_eq!(rewound_valid, batch.valid);
                    }
                }
                (batch, present_count - batch.valid)
            }
            PageLevels::AllNull => unreachable!("handled above"),
        };

        self.finish_byte_array_step(
            batch,
            &target,
            values_bytes,
            page_value_count,
            remaining_valid_hint,
            is_page_end,
        )
    }

    /// Validates trailing page bytes and UTF-8 for a decoded `BYTE_ARRAY` step, updates
    /// `self.values_cursor`, and computes `output_full_needed`.
    fn finish_byte_array_step(
        &mut self,
        batch: ByteArrayDecoded,
        target: &ByteArrayTarget<'_>,
        values_bytes: u32,
        page_value_count: u32,
        remaining_valid_hint: u32,
        is_page_end: bool,
    ) -> Result<ByteArrayStep, PageDecodeError> {
        let consumed =
            u32::try_from(batch.src_consumed).unwrap_or(values_bytes - self.values_cursor);
        let new_cursor = self.values_cursor + consumed;
        if is_page_end && batch.rows == target.row_count && new_cursor != values_bytes {
            return Err(PageDecodeError::Page(PageError::ValuesSize {
                values: page_value_count,
                expected: u64::from(new_cursor),
                found: values_bytes,
            }));
        }
        if target.validate_utf8
            && !validate_utf8_byte_arrays(
                &target.values[..batch.dst_written],
                &target.offsets[..batch.rows as usize * 4],
                target.base_offset,
            )
        {
            return Err(PageDecodeError::InvalidUtf8);
        }
        self.values_cursor = new_cursor;
        let output_full_needed = batch.next_value_size.map(|next_len| {
            (values_bytes - new_cursor)
                .saturating_sub(remaining_valid_hint.saturating_mul(4))
                .max(next_len)
        });
        Ok(ByteArrayStep {
            rows: batch.rows,
            valid: batch.valid,
            bytes_written: batch.dst_written,
            output_full_needed,
        })
    }

    /// Skips `count` rows within this page (never reaching the end of the page),
    /// advancing the level decoder and values cursor.
    ///
    /// Returns `Ok(Some(stop))` when a page stored in `ChunkBytes` is missing its bytes
    /// from `bytes`.
    pub(super) fn skip_rows(
        &mut self,
        bytes: ChunkBytes<'_>,
        scratch: &[u8],
        count: u32,
        value_kind: ValueKind,
        page_value_count: u32,
    ) -> Result<Option<Stopped>, PageDecodeError> {
        if matches!(self.levels, PageLevels::AllNull) {
            return Ok(None);
        }
        if let ValueKind::Fixed(value_width) = value_kind
            && matches!(self.levels, PageLevels::AllValid)
        {
            self.advance_fixed_values(count, value_width, page_value_count, false)?;
            return Ok(None);
        }
        let buf = match self.storage.buffer(bytes, scratch) {
            Ok(buf) => buf,
            Err(stop) => return Ok(Some(stop)),
        };
        let (levels, values) = self.layout.slices(buf);
        let valid = match &mut self.levels {
            PageLevels::AllValid => count,
            PageLevels::AllNull => 0,
            PageLevels::Mixed(decoder) => decoder.skip_validity(levels, count)?,
        };
        match value_kind {
            ValueKind::Fixed(value_width) => {
                self.advance_fixed_values(valid, value_width, page_value_count, false)?;
            }
            ValueKind::ByteArray => {
                let values_bytes = self.layout.values_bytes();
                let skipped = skip_plain_byte_arrays(&values[self.values_cursor as usize..], valid)
                    .map_err(|ByteArrayTruncated| {
                        truncated_byte_array_error(page_value_count, values_bytes)
                    })?;
                let consumed = u32::try_from(skipped).unwrap_or(values_bytes - self.values_cursor);
                self.values_cursor += consumed;
            }
        }
        Ok(None)
    }
}

/// Builds the page error for a truncated PLAIN `BYTE_ARRAY` values section.
const fn truncated_byte_array_error(page_value_count: u32, values_bytes: u32) -> PageDecodeError {
    PageDecodeError::Page(PageError::ValuesSize {
        values: page_value_count,
        expected: values_bytes as u64 + 1,
        found: values_bytes,
    })
}

/// A non-empty data page currently being read or skipped.
///
/// The reader updates its active page in place, batch after batch. The ready state is
/// an `Option` beside the header's facts, not a variant replacing them, so the read loop
/// can prepare a page and keep a reference to it without copying the page out of the
/// reader and back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ActivePage {
    /// File offset of this page's header, for error reporting.
    pub(super) offset: u64,
    /// Total rows in this page (`> 0`).
    pub(super) value_count: u32,
    /// Rows of this page not yet read or skipped (`1..=value_count`).
    pub(super) value_count_left: u32,
    /// What the page header says about the body.
    pub(super) pending: PendingPage,
    /// `None` until the body is needed: then it is fetched, checksummed, and prepared
    /// once. A page with nothing to verify or decompress starts ready.
    pub(super) ready: Option<ReadyPage>,
}

impl ActivePage {
    /// Ensures this page is prepared (fetching, checksumming, and decompressing into
    /// `context.scratch` if needed, without taking the direct-to-output path) and returns
    /// a mutable reference to its [`ReadyPage`], or `Ok(Err(stop))` when bytes are
    /// missing.
    pub(super) fn ensure_ready(
        &mut self,
        bytes: ChunkBytes<'_>,
        context: &mut PrepareContext<'_>,
    ) -> Result<Result<&mut ReadyPage, Stopped>, ReadError> {
        if self.ready.is_none() {
            match self.pending.prepare_for_read(
                bytes,
                self.offset,
                self.value_count,
                self.value_count_left,
                context,
                None,
            )? {
                Prepared::Ready(ready) => self.ready = Some(ready),
                Prepared::Missing(stop) => return Ok(Err(stop)),
                Prepared::Written => unreachable!("direct path not requested"),
            }
        }
        let Some(ready) = &mut self.ready else {
            unreachable!("ready was populated above");
        };
        Ok(Ok(ready))
    }
}

/// Result of unpacking a [`PendingPage`].
enum Unpacked<'a> {
    /// Required or V2 nullable page whose values section has not yet been decompressed.
    Values(UnpackedValues<'a>),
    /// V1 nullable page already decompressed (if compressed), framed, and classified.
    Ready(ReadyPage),
}

/// Unpacked pieces shared by required pages and V2 nullable pages (both store
/// uncompressed levels—empty for required—ahead of the values section).
struct UnpackedValues<'a> {
    def_levels: &'a [u8],
    def_levels_size: u32,
    raw_values: &'a [u8],
    values_bytes: u32,
    levels: PageLevels,
    values_cursor: u32,
}

/// Ensures `scratch` is at least `size` bytes long and returns `&mut scratch[..size]`.
fn ensure_scratch(scratch: &mut Vec<u8>, size: usize) -> &mut [u8] {
    if scratch.len() < size {
        scratch.resize(size, 0);
    }
    &mut scratch[..size]
}

/// Unpacks a verified required page body, accounting for any fixed-width rows already
/// skipped while pending.
const fn unpack_required(
    body: &[u8],
    pending: PendingPage,
    value_count: u32,
    value_count_left: u32,
    value_kind: ValueKind,
) -> UnpackedValues<'_> {
    let values_cursor = match value_kind {
        ValueKind::Fixed(_) => value_count - value_count_left,
        ValueKind::ByteArray => {
            debug_assert!(value_count_left == value_count);
            0
        }
    };
    UnpackedValues {
        def_levels: &[],
        def_levels_size: 0,
        raw_values: body,
        values_bytes: pending.uncompressed_size,
        levels: PageLevels::AllValid,
        values_cursor,
    }
}

/// Unpacks a verified V2 nullable page body, classifying its definition levels and
/// checking uniform-page value byte counts.
fn unpack_v2_nullable(
    body: &[u8],
    uncompressed_size: u32,
    def_levels_size: u32,
    value_count: u32,
    value_kind: ValueKind,
) -> Result<UnpackedValues<'_>, PageDecodeError> {
    let (def_levels, raw_values) = body.split_at(def_levels_size as usize);
    let values_bytes = uncompressed_size - def_levels_size;
    let levels = classify_and_validate_levels(def_levels, values_bytes, value_count, value_kind)?;
    Ok(UnpackedValues {
        def_levels,
        def_levels_size,
        raw_values,
        values_bytes,
        levels,
        values_cursor: 0,
    })
}

/// Builds a [`ReadyPage`] from an unpacked required or V2 nullable page, decompressing
/// values into `context.scratch` when compressed.
fn finalize_unpacked(
    unpacked: &UnpackedValues<'_>,
    pending: PendingPage,
    context: &mut PrepareContext<'_>,
) -> Result<ReadyPage, PageError> {
    debug_assert_eq!(unpacked.def_levels.len(), unpacked.def_levels_size as usize);
    if !pending.compressed {
        return Ok(ReadyPage {
            storage: PageStorage::Bytes {
                offset: pending.body_offset,
                size: pending.stored_size,
            },
            layout: PageLayout {
                levels_start: 0,
                values_start: unpacked.def_levels_size,
                values_end: pending.stored_size,
            },
            levels: unpacked.levels,
            values_cursor: unpacked.values_cursor,
        });
    }
    let layout = match unpacked.levels {
        PageLevels::Mixed(_) => PageLayout {
            levels_start: 0,
            values_start: unpacked.def_levels_size,
            values_end: pending.uncompressed_size,
        },
        PageLevels::AllValid | PageLevels::AllNull => PageLayout {
            levels_start: 0,
            values_start: 0,
            values_end: unpacked.values_bytes,
        },
    };
    let scratch_buf = ensure_scratch(context.scratch, layout.values_end as usize);
    if layout.values_start > 0 {
        scratch_buf[..layout.values_start as usize].copy_from_slice(unpacked.def_levels);
    }
    if unpacked.values_bytes > 0 || !unpacked.raw_values.is_empty() {
        context.codecs.decompress(
            context.codec,
            unpacked.raw_values,
            &mut scratch_buf[layout.values_start as usize..layout.values_end as usize],
        )?;
    }
    Ok(ReadyPage {
        storage: PageStorage::Scratch,
        layout,
        levels: unpacked.levels,
        values_cursor: unpacked.values_cursor,
    })
}

/// Prepares a verified V1 nullable page (compressed or uncompressed) into a
/// [`ReadyPage`].
fn prepare_v1_nullable(
    body: &[u8],
    pending: PendingPage,
    value_count: u32,
    context: &mut PrepareContext<'_>,
) -> Result<ReadyPage, PageDecodeError> {
    let (storage, decompressed) = if pending.compressed {
        let dest = ensure_scratch(context.scratch, pending.uncompressed_size as usize);
        context.codecs.decompress(context.codec, body, dest)?;
        (
            PageStorage::Scratch,
            &context.scratch[..pending.uncompressed_size as usize],
        )
    } else {
        (
            PageStorage::Bytes {
                offset: pending.body_offset,
                size: pending.stored_size,
            },
            body,
        )
    };
    let layout = frame_v1_nullable_body(decompressed)?;
    let values_bytes = layout.values_bytes();
    validate_nullable_values_bounds(value_count, context.value_kind, values_bytes)?;
    let (levels_slice, _) = layout.slices(decompressed);
    let levels =
        classify_and_validate_levels(levels_slice, values_bytes, value_count, context.value_kind)?;
    Ok(ReadyPage {
        storage,
        layout,
        levels,
        values_cursor: 0,
    })
}
