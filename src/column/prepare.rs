//! Preparing one data page: its stored body fetched and its checksum verified, the body
//! decompressed if need be, and its levels framed and classified, once, before its rows
//! are decoded (`page.rs`).

use super::chunk::StoredForm;
use super::delta_byte_array::DeltaByteArrayState;
use super::errors::{PageDecodeError, ReadError};
use super::framing::{
    LevelsEncoding, PageEncoding, PageFormat, PageLayout, classify_levels,
    frame_v1_bit_packed_body, frame_v1_nullable_body,
};
use super::output::{ChunkBytes, Stopped};
use super::page::{ReadyPage, Target};
use crate::kernel::{PageLevels, fill_bits};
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

/// What a chunk's pages share, and the reader's reusable buffers for preparing and
/// decoding one.
pub(super) struct PrepareContext<'a> {
    /// How the chunk's PLAIN pages store a value.
    pub(super) stored_form: StoredForm,
    pub(super) codecs: &'a mut Codecs,
    pub(super) scratch: &'a mut Vec<u8>,
    /// A `DELTA_BYTE_ARRAY` page's decoder and the value before its next, which outlive
    /// a page: a page that begins sets them.
    pub(super) delta_byte_array: &'a mut DeltaByteArrayState,
}

/// Decompresses `src` into exactly `dst`.
///
/// A section with no bytes on either side is left alone: codecs reject empty input, and a
/// page of nothing but nulls stores no values.
fn decompress_section(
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
fn ensure_scratch(scratch: &mut Vec<u8>, size: usize) -> &mut [u8] {
    if scratch.len() < size {
        scratch.resize(size, 0);
    }
    &mut scratch[..size]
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
pub(super) enum Prepared {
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
    pub(super) fn prepare(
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
            LevelsEncoding::Rle,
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
    /// `BIT_PACKED` encoding: in the scratch, the bits of each level byte are reversed in
    /// place, so the levels become one bit-packed run of a hybrid stream, least
    /// significant bit first, and are read from then on as any other levels are.
    ///
    /// Note: an uncompressed page is copied into the scratch to be reversed there, the
    /// page whole, its values too: a copy of every byte of a page no current writer emits
    /// (old parquet-mr files have such pages, and only in nullable columns does it
    /// matter). The ceiling is that one copy a page. If such files are ever read in bulk,
    /// reverse the levels while copying them alone (a reversed-bit copy kernel) and read
    /// the values where they are stored.
    fn prepare_v1_bit_packed(
        self,
        body: &[u8],
        value_count: u32,
        context: &mut PrepareContext<'_>,
    ) -> Result<Prepared, PageDecodeError> {
        let scratch = ensure_scratch(context.scratch, self.uncompressed_size as usize);
        if let Some(codec) = self.codec {
            decompress_section(context.codecs, codec, body, scratch)?;
        } else {
            // A page stored as it is has its two sizes equal (`parse_page_header`).
            scratch.copy_from_slice(body);
        }
        let layout = frame_v1_bit_packed_body(scratch, value_count)?;
        for byte in &mut scratch[..layout.values_start as usize] {
            *byte = byte.reverse_bits();
        }
        let levels = classify_levels(
            layout.slices(scratch).0,
            LevelsEncoding::BitPackedReversed,
            layout.values_bytes(),
            value_count,
            context.stored_form,
            self.encoding,
        )?;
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
}
