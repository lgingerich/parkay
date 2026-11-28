//! Active data-page lifecycle: preparation, checksum verification, row decoding, and
//! intra-page skipping.

use std::ops::Range;

use super::chunk::ValueWidth;
use super::errors::{PageDecodeError, ReadError};
use super::framing::{
    PageFormat, PageLayout, classify_and_validate_levels, frame_v1_nullable_body,
    validate_nullable_values_bounds,
};
use super::output::{ChunkBytes, Stopped};
use crate::kernel::{PageLevels, fill_bits, spread_values};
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
    pub(super) value_width: ValueWidth,
    pub(super) codec: Codec,
    pub(super) codecs: &'a mut Codecs,
    pub(super) scratch: &'a mut Vec<u8>,
}

/// Caller's output slice and optional validity bitmap for one decode step.
pub(super) struct RowTarget<'a> {
    pub(super) values: &'a mut [u8],
    pub(super) validity: Option<&'a mut [u8]>,
    pub(super) bit_offset: usize,
    pub(super) row_count: u32,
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
    pub(super) fn missing_bytes(self) -> Stopped {
        Stopped::MissingBytes {
            start: self.body_offset,
            end: self.body_offset + u64::from(self.stored_size),
        }
    }

    /// Slices the stored page body from `bytes` and verifies its CRC-32 checksum if
    /// present. Returns `Ok(None)` when `bytes` does not hold the full page body.
    pub(super) fn fetch_and_verify(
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
        page: ActivePage,
        context: &mut PrepareContext<'_>,
    ) -> Result<Unpacked<'a>, PageDecodeError> {
        match self.format {
            PageFormat::Required => Ok(Unpacked::Values(unpack_required(body, self, page))),
            PageFormat::V2Nullable { def_levels_size } => {
                debug_assert_eq!(page.value_count_left, page.value_count);
                Ok(Unpacked::Values(unpack_v2_nullable(
                    body,
                    self.uncompressed_size,
                    def_levels_size,
                    page.value_count,
                    context.value_width,
                )?))
            }
            PageFormat::V1Nullable => {
                debug_assert_eq!(page.value_count_left, page.value_count);
                prepare_v1_nullable(body, self, page.value_count, context).map(Unpacked::Ready)
            }
        }
    }

    /// Fetches, verifies, and prepares this pending page for reading.
    ///
    /// When `direct` is `Some` and the page is a compressed required or V2 all-valid
    /// page, decompresses straight into `direct` and returns [`Prepared::Written`].
    /// Otherwise prepares the page into `ChunkBytes` or `context.scratch`.
    ///
    /// Kept out of line: it runs once per page, and inlining it into the per-batch
    /// read loop spills that loop's state to the stack (measured: `int32_small_pages`).
    #[inline(never)]
    pub(super) fn prepare_for_read(
        self,
        bytes: ChunkBytes<'_>,
        page: ActivePage,
        context: &mut PrepareContext<'_>,
        direct: Option<RowTarget<'_>>,
    ) -> Result<Prepared, ReadError> {
        let Some(body) = self.fetch_and_verify(bytes, page.offset)? else {
            return Ok(Prepared::Missing(self.missing_bytes()));
        };
        self.prepare_body_for_read(body, page, context, direct)
            .map_err(|err| err.into_read_error(page.offset))
    }

    /// [`Self::prepare_for_read`] after the body is fetched and verified.
    fn prepare_body_for_read(
        self,
        body: &[u8],
        page: ActivePage,
        context: &mut PrepareContext<'_>,
        direct: Option<RowTarget<'_>>,
    ) -> Result<Prepared, PageDecodeError> {
        let unpacked = match self.unpack(body, page, context)? {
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

    /// Prepares a verified pending page into a [`ReadyPage`] without taking the
    /// direct-to-output fast path.
    pub(super) fn prepare_ready(
        self,
        body: &[u8],
        page: ActivePage,
        context: &mut PrepareContext<'_>,
    ) -> Result<ReadyPage, PageDecodeError> {
        match self.unpack(body, page, context)? {
            Unpacked::Ready(ready) => Ok(ready),
            Unpacked::Values(unpacked) => Ok(finalize_unpacked(&unpacked, self, context)?),
        }
    }
}

/// A data page whose CRC has been verified, levels classified, and bytes made ready to
/// decode or skip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ReadyPage {
    storage: PageStorage,
    layout: PageLayout,
    levels: PageLevels,
    /// Total dense values in `layout.values_start..layout.values_end`
    /// (`layout.values_bytes() / value_width.bytes()`).
    dense_values_total: u32,
    /// Dense values already consumed from `layout.values_start..layout.values_end`.
    dense_values_consumed: u32,
}

impl ReadyPage {
    /// A required, uncompressed page with no checksum to verify: its stored body is
    /// already the PLAIN values, so it is ready without touching its bytes.
    pub(super) const fn stored_required(
        body_offset: u64,
        stored_size: u32,
        value_count: u32,
    ) -> Self {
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
            dense_values_total: value_count,
            dense_values_consumed: 0,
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

    /// Validates and advances `self.dense_values_consumed` by `valid` values, returning
    /// the byte range `from..to` consumed from the dense values section.
    fn advance_values(
        &mut self,
        valid: u32,
        value_width: ValueWidth,
        page_value_count: u32,
        is_page_end: bool,
    ) -> Result<Range<usize>, PageError> {
        debug_assert!(self.dense_values_consumed <= self.dense_values_total);
        let dense_left = self.dense_values_total - self.dense_values_consumed;
        if valid > dense_left || (is_page_end && valid != dense_left) {
            let expected = (u64::from(self.dense_values_consumed) + u64::from(valid))
                * u64::from(value_width.bytes());
            return Err(PageError::ValuesSize {
                values: page_value_count,
                expected,
                found: self.layout.values_bytes(),
            });
        }
        let width = value_width.bytes_usize();
        let from = self.dense_values_consumed as usize * width;
        self.dense_values_consumed += valid;
        let to = self.dense_values_consumed as usize * width;
        Ok(from..to)
    }

    /// Decodes `target.row_count` rows from `buf` into `target`, advancing `self` and
    /// returning the number of valid (non-null) rows decoded.
    pub(super) fn decode_rows(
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
                let from = self.dense_values_consumed as usize * value_width.bytes_usize();
                debug_assert_eq!(
                    row_bytes,
                    target.row_count as usize * value_width.bytes_usize()
                );
                debug_assert!(from + row_bytes <= values.len());
                target
                    .values
                    .copy_from_slice(&values[from..from + row_bytes]);
                self.dense_values_consumed += target.row_count;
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
                    self.advance_values(valid, value_width, page_value_count, is_page_end)?;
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

    /// Skips `count` rows within this page (never reaching the end of the page),
    /// advancing the level decoder and dense values cursor.
    ///
    /// Returns `Ok(Some(stop))` when a mixed-level page stored in `ChunkBytes` is
    /// missing its bytes from `bytes`.
    pub(super) fn skip_rows(
        &mut self,
        bytes: ChunkBytes<'_>,
        scratch: &[u8],
        count: u32,
        value_width: ValueWidth,
        page_value_count: u32,
    ) -> Result<Option<Stopped>, PageDecodeError> {
        let valid = match &mut self.levels {
            PageLevels::AllValid => count,
            PageLevels::AllNull => 0,
            PageLevels::Mixed(decoder) => {
                let buf = match self.storage.buffer(bytes, scratch) {
                    Ok(buf) => buf,
                    Err(stop) => return Ok(Some(stop)),
                };
                let (levels, _) = self.layout.slices(buf);
                decoder.skip_validity(levels, count)?
            }
        };
        self.advance_values(valid, value_width, page_value_count, false)?;
        Ok(None)
    }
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
    dense_values_total: u32,
    levels: PageLevels,
    dense_values_consumed: u32,
}

/// Ensures `scratch` is at least `size` bytes long and returns `&mut scratch[..size]`.
fn ensure_scratch(scratch: &mut Vec<u8>, size: usize) -> &mut [u8] {
    if scratch.len() < size {
        scratch.resize(size, 0);
    }
    &mut scratch[..size]
}

/// Unpacks a verified required page body, accounting for any rows already skipped while
/// pending.
const fn unpack_required(
    body: &[u8],
    pending: PendingPage,
    page: ActivePage,
) -> UnpackedValues<'_> {
    UnpackedValues {
        def_levels: &[],
        def_levels_size: 0,
        raw_values: body,
        values_bytes: pending.uncompressed_size,
        dense_values_total: page.value_count,
        levels: PageLevels::AllValid,
        dense_values_consumed: page.value_count - page.value_count_left,
    }
}

/// Unpacks a verified V2 nullable page body, classifying its definition levels and
/// checking uniform-page value byte counts.
fn unpack_v2_nullable(
    body: &[u8],
    uncompressed_size: u32,
    def_levels_size: u32,
    value_count: u32,
    value_width: ValueWidth,
) -> Result<UnpackedValues<'_>, PageDecodeError> {
    let (def_levels, raw_values) = body.split_at(def_levels_size as usize);
    let values_bytes = uncompressed_size - def_levels_size;
    let levels = classify_and_validate_levels(def_levels, values_bytes, value_count, value_width)?;
    Ok(UnpackedValues {
        def_levels,
        def_levels_size,
        raw_values,
        values_bytes,
        dense_values_total: value_width.values_in(values_bytes),
        levels,
        dense_values_consumed: 0,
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
    debug_assert_eq!(
        unpacked.dense_values_total,
        context.value_width.values_in(unpacked.values_bytes)
    );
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
            dense_values_total: unpacked.dense_values_total,
            dense_values_consumed: unpacked.dense_values_consumed,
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
        dense_values_total: unpacked.dense_values_total,
        dense_values_consumed: unpacked.dense_values_consumed,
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
    validate_nullable_values_bounds(value_count, context.value_width, values_bytes)?;
    let (levels_slice, _) = layout.slices(decompressed);
    let levels =
        classify_and_validate_levels(levels_slice, values_bytes, value_count, context.value_width)?;
    Ok(ReadyPage {
        storage,
        layout,
        levels,
        dense_values_total: context.value_width.values_in(values_bytes),
        dense_values_consumed: 0,
    })
}
