//! One page of a column chunk, read or skipped a step at a time.
//!
//! - `header.rs`: a page header held to its chunk ([`PageEncoding`],
//!   [`parse_page_header`]) and the size checks a header and a page's levels allow.
//! - `prepare.rs`: making a page ready ([`PendingPage::prepare`]): its stored body fetched
//!   and checksummed, decompressed, framed through `crate::page`, and its levels classified.
//! - `values/`: the values cursor each encoding keeps across a page's steps, and the one
//!   `match` a step on how the page encodes its values.
//! - `mod.rs`: the page being read ([`ActivePage`]) and a ready page's steps,
//!   [`ReaderBuffers`] and [`StepTarget`], and loading the dictionary page.

mod header;
mod prepare;
mod values;

pub(super) use header::{PageEncoding, ParsedHeader, parse_page_header};
pub(super) use prepare::{PendingPage, StoredBody};
pub(super) use values::{DeltaByteArrayState, ValuesBuffers};

use super::chunk::{ChunkPlan, ValuesLayout};
use super::errors::DecodeError;
use super::layout::dictionary::DictionaryBuffer;
use super::layout::{PageEntries, Step, ValuesDecode, ValuesTarget};
use super::levels::{LevelsTarget, PageLevels};
use super::output::{ChunkBytes, Stopped};
use crate::errors::ReadError;
use crate::page::{Codecs, PageLayout};
use prepare::Prepared;
use values::ValuesState;

/// The reader's reusable buffers borrowed once per call for preparing and decoding pages.
pub(in crate::column) struct ReaderBuffers<'a> {
    pub(in crate::column) codecs: &'a mut Codecs,
    /// A page decompressed to be read.
    pub(in crate::column) scratch: &'a mut Vec<u8>,
    pub(in crate::column) values: ValuesBuffers<'a>,
}

/// The caller's buffers one step writes: the bitmaps its levels write, and its values.
/// The step's first slot is at `values.bit_offset` in every bitmap.
pub(super) struct StepTarget<'a, 'b> {
    pub(super) levels: LevelsTarget<'a, 'b>,
    pub(super) values: ValuesTarget<'a>,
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

    /// Decodes the entries of `target`'s slots from `buf`, the page's body, into
    /// `target`, fewer only when byte arrays fill the values buffer.
    fn decode_step(
        &mut self,
        buf: &[u8],
        plan: ChunkPlan,
        target: StepTarget<'_, '_>,
        values_buffers: &mut ValuesBuffers<'_>,
        page: PageEntries,
    ) -> Result<Step, DecodeError> {
        let StepTarget {
            levels: mut levels_target,
            values: values_target,
        } = target;
        // Every entry of a column without repetition fills one slot.
        let entry_count = values_target.slot_count;
        let bit_offset = values_target.bit_offset;
        let (levels, values) = self.layout.slices(buf);
        let levels_before = self.levels;
        let slot_validity =
            self.levels
                .decode(levels, &mut levels_target, bit_offset, entry_count)?;
        let step = self.values.decode_step(
            values,
            plan,
            slot_validity,
            values_target,
            values_buffers,
            page,
        )?;
        if step.slots < entry_count {
            // Byte arrays filled the values buffer: rewind levels and ancestor null counts
            // to the slot that did not fit, where the next read resumes.
            self.levels.rewind_step(
                levels_before,
                levels,
                &mut levels_target,
                bit_offset,
                step.slots..entry_count,
            )?;
        }
        // The page's last entry ends its values: bytes or delta values left over are an
        // error, and for split values, levels that disagree with the streams' length. This
        // is the one place that is checked, for every stored form and encoding.
        if step.slots == page.left {
            self.values.check_page_end(
                plan.stored_form,
                values,
                page.count,
                values_buffers.delta_byte_array,
            )?;
        }
        Ok(step)
    }

    /// Passes over `count` entries of `buf`, the page's body, fewer than the page has
    /// left, advancing the levels and values cursors without writing anything.
    fn skip_entries(
        &mut self,
        buf: &[u8],
        count: u32,
        plan: ChunkPlan,
        page_entry_count: u32,
        delta_byte_array: &mut DeltaByteArrayState,
    ) -> Result<(), DecodeError> {
        let (levels, values) = self.layout.slices(buf);
        let value_count = self.levels.skip(levels, count)?;
        self.values.skip(
            values,
            value_count,
            plan.stored_form,
            page_entry_count,
            delta_byte_array,
        )
    }
}

/// A data page, or the dictionary page, being read or skipped.
///
/// The reader updates its active page in place, batch after batch. The ready state is
/// an `Option` beside the header's facts, not a variant replacing them, so the read loop
/// can prepare a page and keep a reference to it without copying the page out of the
/// reader and back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ActivePage {
    /// Entries in the page (`> 0` for a data page).
    entry_count: u32,
    /// Entries not yet read or skipped (`1..=entry_count` between calls).
    entry_count_left: u32,
    /// Entries skipped that `ready`'s cursors have not been moved past yet.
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
    /// A page of `entry_count` entries, none read yet. Only a dictionary page may have
    /// none.
    pub(super) const fn new(entry_count: u32, pending: PendingPage) -> Self {
        // A PLAIN page with no levels and nothing to verify or decompress is its values as
        // stored, so it starts ready without a call to prepare it (measured at 12–17% of
        // `int32_small_pages` reads; `docs/perf/column-read.md`).
        let is_stored_values = pending.definition_levels.is_none()
            && matches!(pending.encoding, PageEncoding::Plain)
            && pending.codec.is_none()
            && pending.body.crc.is_none();
        let ready = if is_stored_values {
            let layout = PageLayout::values_only(pending.body.size);
            Some(ReadyPage::plain(false, layout, PageLevels::AllValid))
        } else {
            None
        };
        Self {
            entry_count,
            entry_count_left: entry_count,
            skip_pending: 0,
            pending,
            ready,
        }
    }

    /// Entries in the page.
    pub(super) const fn entry_count(&self) -> u32 {
        self.entry_count
    }

    /// Entries not yet read or skipped.
    pub(super) const fn entries_left(&self) -> u32 {
        self.entry_count_left
    }

    /// Passes over `count` entries (`<= entries_left`) without touching the page's body.
    pub(super) const fn skip(&mut self, count: u32) {
        debug_assert!(count <= self.entry_count_left);
        self.entry_count_left -= count;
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
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
    ) -> Result<Option<Stopped>, ReadError> {
        if self.ready.is_some() {
            return Ok(None);
        }
        match self
            .pending
            .prepare(bytes, self.entry_count, plan, buffers, None)?
        {
            Prepared::Ready(ready) => self.ready = Some(ready),
            // Only a page handed a target to decompress into is written, and this one is
            // handed none: it stays unprepared, and its first read prepares it.
            Prepared::Written => {}
            Prepared::Missing(stop) => return Ok(Some(stop)),
        }
        Ok(None)
    }

    /// Decodes the entries of `target`'s slots (`1..=entries_left`) into `target`,
    /// preparing the page first if no read has needed it yet. Fewer are decoded only when
    /// byte arrays fill the values buffer.
    ///
    /// Returns `Ok(Err(stop))` when `bytes` does not hold the page's body.
    pub(super) fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        mut target: StepTarget<'_, '_>,
    ) -> Result<Result<Step, Stopped>, ReadError> {
        // Every entry of a column without repetition fills one slot.
        let entry_count = target.values.slot_count;
        debug_assert!(entry_count > 0);
        debug_assert!(entry_count <= self.entry_count_left);
        let page_offset = self.pending.body.page_offset;
        let ready = if let Some(ready) = &mut self.ready {
            ready
        } else {
            // A fixed-width batch that takes the page whole can be decompressed into, when
            // its slots are the stored values as they are.
            let is_stored_values =
                plan.codes.is_none() && matches!(plan.values_decode, ValuesDecode::Fixed(_));
            let is_whole_page = entry_count == self.entry_count && is_stored_values;
            let direct = is_whole_page.then_some(&mut *target.values.values);
            match self
                .pending
                .prepare(bytes, self.entry_count, plan, buffers, direct)?
            {
                Prepared::Ready(ready) => self.ready.insert(ready),
                Prepared::Written => {
                    PageLevels::fill_all_valid(
                        &mut target.levels,
                        target.values.bit_offset,
                        entry_count,
                    );
                    self.entry_count_left = 0;
                    return Ok(Ok(Step::whole(
                        entry_count,
                        entry_count,
                        target.values.values.len(),
                    )));
                }
                Prepared::Missing(stop) => return Ok(Err(stop)),
            }
        };
        let ReaderBuffers {
            scratch,
            values: values_buffers,
            ..
        } = buffers;
        let buf = if ready.in_scratch {
            scratch.as_slice()
        } else {
            match self.pending.body.fetch(bytes) {
                Some(body) => body,
                None => return Ok(Err(self.pending.body.missing_bytes())),
            }
        };
        if self.skip_pending > 0 {
            ready
                .skip_entries(
                    buf,
                    self.skip_pending,
                    plan,
                    self.entry_count,
                    values_buffers.delta_byte_array,
                )
                .map_err(|err| err.into_read_error(page_offset))?;
            self.skip_pending = 0;
        }
        let page = PageEntries {
            count: self.entry_count,
            left: self.entry_count_left,
        };
        let step = ready
            .decode_step(buf, plan, target, values_buffers, page)
            .map_err(|err| err.into_read_error(page_offset))?;
        // A step's slots are as many of the page's entries.
        self.entry_count_left -= step.slots;
        Ok(Ok(step))
    }

    /// Reads this dictionary page into `dictionary`, as the required PLAIN page it is,
    /// through the same [`Self::read`] as a data page, all its entries in one step.
    ///
    /// Returns `Ok(Some(stop))` if `bytes` does not hold the page's body. The storage holds
    /// every entry, so the read never stops for room. A compressed page decompresses
    /// through the scratch, which no page is using: a page is prepared only by a read, and
    /// a read loads the dictionary first.
    pub(super) fn load_dictionary(
        mut self,
        dictionary: &mut DictionaryBuffer,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
    ) -> Result<Option<Stopped>, ReadError> {
        let entry_count = self.entry_count;
        // The entry count comes from the header, so the header alone must not size an
        // allocation larger than the page it describes.
        if entry_count > 0 {
            let stop = match plan.values_decode {
                // A converted entry can be 32 times as wide as its stored bytes (a decimal
                // stored in 1 byte), and a compressed page's stored bytes say nothing of
                // how many entries it holds. The page is prepared first, so the entries
                // are allocated only for bytes that were really decompressed.
                ValuesDecode::Converted(_) => self.prepare(bytes, plan, buffers)?,
                // Entries as wide as they are stored take no more than the page's
                // decompressed size, which the scratch is sized by too.
                ValuesDecode::Fixed(_) | ValuesDecode::Bits | ValuesDecode::ByteArray { .. } => {
                    match self.pending.body.fetch(bytes) {
                        Some(_) => None,
                        None => Some(self.pending.body.missing_bytes()),
                    }
                }
            };
            if let Some(stop) = stop {
                return Ok(Some(stop));
            }
        }
        // `None` for byte arrays.
        let value_size = match plan.values_layout() {
            ValuesLayout::Fixed { value_size } => Some(value_size),
            ValuesLayout::Variable => None,
            // `parse_page_header` turns away a dictionary page in a chunk of bits, so this
            // is not reached; it is the same error, not a panic.
            ValuesLayout::Bitmap => {
                return Err(ReadError::UnexpectedDictionary {
                    offset: self.pending.body.page_offset,
                });
            }
        };
        let (values, offsets) = match value_size {
            Some(value_size) => (
                dictionary.prepare_fixed(entry_count, value_size),
                &mut [][..],
            ),
            None => dictionary.prepare_byte_arrays(self.pending.uncompressed_size, entry_count),
        };
        let bytes_written = if entry_count > 0 {
            let target = StepTarget {
                levels: LevelsTarget::empty(),
                values: ValuesTarget {
                    values,
                    offsets,
                    bit_offset: 0,
                    base_offset: 0,
                    slot_count: entry_count,
                },
            };
            let step = match self.read(bytes, plan, buffers, target)? {
                Ok(step) => step,
                Err(stop) => return Ok(Some(stop)),
            };
            debug_assert_eq!(step.slots, entry_count);
            debug_assert!(step.output_full_needed.is_none());
            step.bytes_written
        } else {
            0
        };
        match value_size {
            Some(_) => dictionary.finish_fixed(entry_count),
            None => dictionary.finish_byte_arrays(entry_count, bytes_written),
        }
        Ok(None)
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
            Self::Pending(page) => Some(page.entry_count()),
            Self::Ready { entry_count } => Some(entry_count),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::chunk::TypeEncodings;
    use crate::column::layout::StoredForm;
    use crate::column::output::AncestorValidity;
    use crate::page::{LevelsEncoding, V2LevelsSizes};
    use header::PageFormat;

    #[test]
    fn a_full_values_buffer_rolls_the_levels_and_ancestors_back_to_the_slot_that_did_not_fit() {
        // A version 2 page of 8 entries of PLAIN byte arrays, entries 0, 2, 4, and 5 valid.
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
            format: PageFormat::V2(V2LevelsSizes {
                repetition_levels_size: 0,
                definition_levels_size: 2,
            }),
            definition_levels: Some(LevelsEncoding::Rle),
        };
        let mut page = ActivePage::new(8, pending);
        let bytes = ChunkBytes::new(&body, 0);
        let (mut codecs, mut scratch) = (Codecs::new(), Vec::new());
        let dictionary = DictionaryBuffer::default();
        let mut delta_byte_array = DeltaByteArrayState::default();
        let mut buffers = ReaderBuffers {
            codecs: &mut codecs,
            scratch: &mut scratch,
            values: ValuesBuffers {
                dictionary: &dictionary,
                delta_byte_array: &mut delta_byte_array,
            },
        };
        let plan = ChunkPlan {
            stored_form: StoredForm::ByteArray,
            values_decode: ValuesDecode::ByteArray {
                validate_utf8: false,
            },
            codes: None,
            type_encodings: TypeEncodings::DeltaByteArray,
            definition_level_max: 1,
            codec: None,
        };
        let mut validity = [0_u8; 1];
        let mut ancestor_bitmap = [0_u8; 1];
        let mut ancestors = [AncestorValidity::new(1, &mut ancestor_bitmap)];

        // Room for the first value only: the step ends at slot 2, and the null slot before
        // it is all the ancestor keeps of the levels decoded past it.
        let mut first_values = [0_u8; 3];
        let mut first_offsets = [0_u8; 32];
        let first_step = StepTarget {
            levels: LevelsTarget {
                leaf: Some(&mut validity),
                ancestors: &mut ancestors,
            },
            values: ValuesTarget {
                values: &mut first_values,
                offsets: &mut first_offsets,
                bit_offset: 0,
                base_offset: 0,
                slot_count: 8,
            },
        };
        assert_eq!(
            page.read(bytes, plan, &mut buffers, first_step),
            Ok(Ok(Step {
                slots: 2,
                values: 1,
                bytes_written: 2,
                // The bytes of the three values left.
                output_full_needed: Some(6),
            }))
        );
        assert_eq!(first_values[..2], *b"ab");
        assert_eq!(ancestors[0].null_count(), 1);
        assert_eq!(page.entries_left(), 6);

        // Passing over entry 2 moves the levels and values past it when the page is next
        // read, which runs to the page's end and checks every value byte was read.
        page.skip(1);
        let mut last_values = [0_u8; 16];
        let mut last_offsets = [0_u8; 20];
        let last_step = StepTarget {
            levels: LevelsTarget {
                leaf: Some(&mut validity),
                ancestors: &mut ancestors,
            },
            values: ValuesTarget {
                values: &mut last_values,
                offsets: &mut last_offsets,
                bit_offset: 3,
                base_offset: 2,
                slot_count: 5,
            },
        };
        assert_eq!(
            page.read(bytes, plan, &mut buffers, last_step),
            Ok(Ok(Step::whole(5, 2, 4)))
        );
        assert_eq!(last_values[..4], *b"efgh");
        assert_eq!(ancestors[0].null_count(), 4);
        assert_eq!(page.entries_left(), 0);
        assert_eq!(validity, [0b0011_0101]);
        assert_eq!(ancestor_bitmap, validity);
    }
}
