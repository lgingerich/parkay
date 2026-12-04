//! One page of a column chunk, read or skipped a step at a time.
//!
//! - `header.rs`: a page header held to its chunk ([`ChunkShape`], [`PageEncoding`],
//!   [`parse_page_header`]) and the size checks a header and a page's levels allow.
//! - `prepare.rs`: making a page ready ([`PendingPage::prepare`]): its stored body fetched
//!   and checksummed, decompressed, framed through `crate::page`, and its levels classified.
//! - `values/`: the values cursor each encoding keeps across a page's steps, and the one
//!   `match` a step on how the page encodes its values.
//! - `mod.rs`: the page being read ([`ActivePage`]), a ready page's steps with their
//!   `OutputFull` rollback, and loading the dictionary page.

mod header;
mod prepare;
mod values;

pub(super) use header::{ChunkShape, PageEncoding, ParsedHeader, parse_page_header};
pub(super) use prepare::{PendingPage, PrepareContext, StoredBody};
pub(super) use values::DeltaByteArrayState;

use super::chunk::ValuesLayout;
use super::layout::dictionary::DictionaryBuffer;
use super::layout::{CodesDecode, PageRows, Step, StoredForm, Target, ValuesDecode};
use super::levels::PageLevels;
use super::output::{ChunkBytes, Stopped};
use crate::errors::{DecodeError, ReadError};
use crate::page::PageLayout;
use crate::primitives::{count_ones_bits, fill_bits};
use header::PageFormat;
use prepare::Prepared;
use values::{ValuesBuffers, ValuesState};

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
            values: ValuesState::plain(),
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
            levels.values(),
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

    /// Decodes `target.row_count` rows from `buf` into `target`, its ancestors' bitmaps
    /// included, fewer only when byte arrays fill its values.
    fn decode_rows(
        &mut self,
        buf: &[u8],
        decode: Decode,
        mut target: Target<'_, '_>,
        buffers: &mut ValuesBuffers<'_>,
        page: PageRows,
    ) -> Result<Step, DecodeError> {
        let (levels, values) = self.layout.slices(buf);
        let row_count = target.row_count;
        let bit_offset = target.bit_offset;
        let levels_before = self.levels;
        // The levels fill the validity and ancestor bitmaps; the values step is handed the
        // rest of the target.
        let ancestors = std::mem::take(&mut target.ancestors);
        let row_validity = self.levels.decode(
            levels,
            target.validity.take(),
            ancestors,
            bit_offset,
            row_count,
        )?;
        let step = self
            .values
            .decode_step(values, decode, row_validity, target, buffers, page)?;
        if step.rows < row_count {
            // Byte arrays filled the values buffer: the levels go back to the row that
            // did not fit, where the next read resumes.
            self.levels = levels_before;
            let valid_before = self.levels.skip(levels, step.rows)?;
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
        let valid_count = self.levels.skip(levels, count)?;
        self.values.skip(
            values,
            valid_count,
            stored_form,
            page_value_count,
            delta_byte_array,
        )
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

    /// Decodes `target.row_count` rows (`1..=rows_left`) into `target`, its ancestors'
    /// bitmaps included, preparing the page first if no read has needed it yet. Fewer
    /// rows are decoded only when byte arrays fill the target's values.
    ///
    /// Returns `Ok(Err(stop))` when `bytes` does not hold the page's body.
    pub(super) fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        context: &mut PrepareContext<'_>,
        decode: Decode,
        mut target: Target<'_, '_>,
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
                    for ancestor in target.ancestors {
                        fill_bits(ancestor.bitmap, target.bit_offset, self.value_count, true);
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
            .decode_rows(buf, decode, target, &mut buffers, page)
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
                    ancestors: &mut [],
                    bit_offset: 0,
                    base_offset: 0,
                    row_count: entry_count,
                };
                let step = match page.read(bytes, context, decode, target, &empty_dict)? {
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
                    ancestors: &mut [],
                    bit_offset: 0,
                    base_offset: 0,
                    row_count: entry_count,
                };
                let step = match page.read(bytes, context, decode, target, &empty_dict)? {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::output::AncestorValidity;
    use crate::page::Codecs;

    #[test]
    fn a_full_values_buffer_rolls_the_levels_and_ancestors_back_to_the_row_that_did_not_fit() {
        // A version 2 page of 8 rows of PLAIN byte arrays, rows 0, 2, 4, and 5 valid.
        let mut body = vec![0x03, 0b0011_0101];
        for value in [b"ab", b"cd", b"ef", b"gh"] {
            body.extend(2_u32.to_le_bytes());
            body.extend(value);
        }
        let size = u32::try_from(body.len()).unwrap();
        let pending = PendingPage {
            body: StoredBody {
                page_offset: 0,
                offset: 0,
                size,
                crc: None,
            },
            uncompressed_size: size,
            codec: None,
            encoding: PageEncoding::Plain,
            format: PageFormat::V2Nullable {
                rep_levels_size: 0,
                def_levels_size: 2,
            },
        };
        let mut page = ActivePage::new(8, pending);
        let bytes = ChunkBytes::new(&body, 0);
        let mut codecs = Codecs::new();
        let mut scratch = Vec::new();
        let mut delta_byte_array = DeltaByteArrayState::default();
        let mut context = PrepareContext {
            stored_form: StoredForm::ByteArray,
            definition_level_max: 1,
            codecs: &mut codecs,
            scratch: &mut scratch,
            delta_byte_array: &mut delta_byte_array,
        };
        let decode = Decode {
            values: ValuesDecode::ByteArray {
                validate_utf8: false,
            },
            codes: None,
        };
        let dictionary = DictionaryBuffer::default();
        let mut validity = [0_u8; 1];
        let mut ancestor_bitmap = [0_u8; 1];
        let mut ancestors = [AncestorValidity::new(1, &mut ancestor_bitmap)];

        // Room for the first value only: the step ends at row 2, and the null row before
        // it is all the ancestor keeps of the levels decoded past it.
        let mut first_values = [0_u8; 3];
        let mut first_offsets = [0_u8; 32];
        let first_target = Target {
            values: &mut first_values,
            offsets: &mut first_offsets,
            validity: Some(&mut validity),
            ancestors: &mut ancestors,
            bit_offset: 0,
            base_offset: 0,
            row_count: 8,
        };
        assert_eq!(
            page.read(bytes, &mut context, decode, first_target, &dictionary),
            Ok(Ok(Step {
                rows: 2,
                valid: 1,
                bytes_written: 2,
                // The bytes of the three values left.
                output_full_needed: Some(6),
            }))
        );
        assert_eq!(first_values[..2], *b"ab");
        assert_eq!(ancestors[0].null_count(), 1);
        assert_eq!(page.rows_left(), 6);

        // Passing over row 2 moves the levels and values past it when the page is next
        // read, which runs to the page's end and checks every value byte was read.
        page.skip(1);
        let mut last_values = [0_u8; 16];
        let mut last_offsets = [0_u8; 20];
        let last_target = Target {
            values: &mut last_values,
            offsets: &mut last_offsets,
            validity: Some(&mut validity),
            ancestors: &mut ancestors,
            bit_offset: 3,
            base_offset: 2,
            row_count: 5,
        };
        assert_eq!(
            page.read(bytes, &mut context, decode, last_target, &dictionary),
            Ok(Ok(Step::whole(5, 2, 4)))
        );
        assert_eq!(last_values[..4], *b"efgh");
        assert_eq!(ancestors[0].null_count(), 4);
        assert_eq!(page.rows_left(), 0);
        assert_eq!(validity, [0b0011_0101]);
        assert_eq!(ancestor_bitmap, validity);
    }
}
