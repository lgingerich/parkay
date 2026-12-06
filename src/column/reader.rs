//! [`ColumnReader`]: decoding one column chunk into the caller's buffers.

use super::chunk::{Chunk, ValuesLayout};
use super::layout::dictionary::DictionaryBuffer;
use super::layout::{CodeWidth, CodesDecode, Target, ValuesDecode};
use super::options::ReadOptions;
use super::output::{ChunkBytes, ColumnOutput, Progress, Stopped};
use super::page::{
    ActivePage, ChunkShape, Decode, DeltaByteArrayState, DictionaryState, PageEncoding,
    ParsedHeader, PrepareContext, StoredBody, load_dictionary_page, parse_page_header,
};
use crate::errors::ReadError;
use crate::limits::Limits;
use crate::page::{Codecs, page_frame};
use crate::primitives::fill_bits;

/// The fewest bytes asked for when a page header is not in the bytes passed. Each
/// further request for the same header doubles what was passed.
const HEADER_FETCH_SIZE_MIN: u64 = 256;

/// Reads one column, chunk after chunk, into buffers the caller owns.
///
/// Keep one per column and reuse it across column chunks and files: call
/// [`begin`](Self::begin) for each chunk, then [`read`](Self::read) or
/// [`skip`](Self::skip) until the chunk ends. When
/// [`ReadOptions::with_dictionary_codes`] is active for an all-dictionary chunk
/// ([`is_dictionary_codes`](Self::is_dictionary_codes) returns `true`), call
/// [`read_dictionary`](Self::read_dictionary) once first, then [`read`](Self::read) to
/// receive narrow unsigned integer codes (`u8`, `u16`, or `u32`). To also build validity
/// bitmaps for optional ancestor structs in the same pass over definition levels, attach
/// them with [`ColumnOutput::with_ancestors`].
///
/// A reader holds positions and counts, and no reference to the chunk's bytes, so the
/// same bytes are passed to every call. It performs no I/O, starts no threads, and shares
/// nothing: each call runs to its end on the thread that made it. It allocates only to
/// grow its scratch or dictionary storage for a page larger than any it has seen before,
/// or the buffer of a `DELTA_BYTE_ARRAY` page's previous value for a value longer than
/// any before.
#[derive(Debug, Default)]
pub struct ColumnReader {
    /// Byte offset in the file of the next page header.
    position: u64,
    /// Byte offset in the file of the byte after the chunk's last.
    chunk_end: u64,
    /// Values of the chunk in pages not yet started.
    value_count_left: u64,
    /// What [`begin`](Self::begin) recorded of the current chunk, or `None` before it is
    /// called.
    chunk: Option<ChunkShape>,
    /// Whether dictionary-codes mode is active for the current chunk.
    dictionary_codes: bool,
    /// Whether at least one data page header has been consumed in this chunk.
    seen_data_page: bool,
    /// Caller options for checksum verification and UTF-8 validation.
    options: ReadOptions,
    /// The limit a page's decompressed size is checked against.
    limits: Limits,
    /// Lifecycle state of the chunk's dictionary page, if any.
    dict_state: DictionaryState,
    /// Current non-empty data page being read or skipped, if any.
    page: Option<ActivePage>,
    /// A decompressed page. Kept at its high-water length so pages after the first do
    /// not reallocate or zero-fill.
    scratch: Vec<u8>,
    /// Reusable storage for the decoded entries of a materialized dictionary.
    dictionary: DictionaryBuffer,
    /// The decoder of a `DELTA_BYTE_ARRAY` page, and reusable storage for the value before
    /// its next, which a page's reads and skips carry from one call to the next.
    delta_byte_array: DeltaByteArrayState,
}

/// What one `read` or `read_dictionary` call got through.
struct Batch {
    rows: u32,
    nulls: u32,
    /// Bytes written into the values buffer.
    values_size: u64,
    stopped: Stopped,
}

impl ColumnReader {
    /// A reader with no chunk begun. Reading from it finds the end of a chunk at once.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts reading `chunk`, dropping whatever was left of the chunk before it.
    pub fn begin(&mut self, chunk: &Chunk, limits: &Limits, options: ReadOptions) {
        let range = chunk.byte_range();
        self.position = range.start;
        self.chunk_end = range.end;
        self.value_count_left = chunk.value_count();
        let value_form = chunk.value_form();
        self.chunk = Some(ChunkShape {
            stored_form: value_form.stored_form(),
            values_decode: ValuesDecode::new(value_form, options.validate_utf8()),
            type_encodings: chunk.type_encodings(),
            definition_level_max: chunk.definition_level_max(),
            codec: chunk.codec(),
        });
        self.dictionary_codes = options.dictionary_codes() && chunk.is_dictionary_encoded();
        self.seen_data_page = false;
        self.options = options;
        self.limits = *limits;
        self.dict_state = DictionaryState::None;
        self.page = None;
    }

    /// Whether the current chunk is being read as compact dictionary codes (`true` when
    /// [`ReadOptions::dictionary_codes`] was enabled and
    /// [`Chunk::is_dictionary_encoded`] is `true`).
    #[must_use]
    pub const fn is_dictionary_codes(&self) -> bool {
        self.dictionary_codes
    }

    /// Width in bytes (`1`, `2`, or `4`) of each unsigned integer code written by
    /// [`read`](Self::read) in dictionary-codes mode once
    /// [`read_dictionary`](Self::read_dictionary) has completed, or `None` otherwise.
    #[must_use]
    pub const fn dictionary_code_size(&self) -> Option<u32> {
        match self.dict_state {
            DictionaryState::Ready { entry_count } if self.dictionary_codes => {
                Some(CodeWidth::for_dict_len(entry_count).bytes())
            }
            _ => None,
        }
    }

    /// Number of entries in the current chunk's dictionary once its header has been read,
    /// or `None` if no dictionary has been seen yet.
    #[must_use]
    pub const fn dictionary_value_count(&self) -> Option<u32> {
        self.dict_state.entry_count()
    }

    /// Decodes the chunk's dictionary page into `output` when dictionary-codes mode is
    /// active ([`is_dictionary_codes`](Self::is_dictionary_codes)).
    ///
    /// The entries are written in the chunk's [`Chunk::values_layout`], as a read writes
    /// rows: fixed-width values in `output.values` (`INT96` and decimals converted, as
    /// rows are), or variable-width `BYTE_ARRAY` values in `output.values` +
    /// `output.offsets`. For a fixed-width layout ([`ValuesLayout::Fixed`], which a
    /// `BYTE_ARRAY` decimal has too), if `output.values` is too small this
    /// returns [`ReadError::OutputTooSmall`] with the exact required byte length without
    /// consuming the dictionary body, so the caller can resize and call again. For a
    /// variable-width layout ([`ValuesLayout::Variable`]), `output.offsets` must hold
    /// `(entries + 1) * 4` bytes and `output.values` streams cleanly via
    /// [`Stopped::OutputFull`].
    ///
    /// Once this returns [`Stopped::Done`], [`dictionary_code_size`](Self::dictionary_code_size)
    /// reports the narrowest unsigned integer code width (`1`, `2`, or `4` bytes) and
    /// [`read`](Self::read) emits codes into `output.values`.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::DictionaryCodesNotActive`] if dictionary-codes mode is not
    /// active, buffer-sizing errors if `output` is too small,
    /// [`ReadError::InvalidAncestorThreshold`] if `output` carries ancestor validity
    /// buffers, [`ReadError::InvalidUtf8`] for invalid UTF-8 when
    /// [`ReadOptions::validate_utf8`] is enabled, [`ReadError::DecimalTooWide`] for a
    /// `BYTE_ARRAY` decimal entry too long for its integer, or page/checksum errors if
    /// the dictionary page is missing or malformed.
    pub fn read_dictionary(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_, '_>,
    ) -> Result<Progress, ReadError> {
        let Some(shape) = self.chunk else {
            return Err(ReadError::DictionaryCodesNotActive);
        };
        // The dictionary's entries are the chunk's values.
        let decode = Decode {
            values: shape.values_decode,
            codes: None,
        };
        if !self.dictionary_codes {
            return Err(ReadError::DictionaryCodesNotActive);
        }
        // Bounded: every pass consumes a page header or leaves. A data page ahead of the
        // dictionary is an error in a chunk read as codes, so only index pages are passed.
        let mut page = loop {
            match self.dict_state {
                DictionaryState::None => {
                    if self.position == self.chunk_end {
                        return Err(ReadError::DictionaryMissing {
                            offset: self.position,
                        });
                    }
                    if let Some(stop) = self.page_begin(bytes, shape)? {
                        return Ok(Progress::stopped_at(stop));
                    }
                }
                DictionaryState::Pending(page) => break page,
                DictionaryState::Ready { .. } => {
                    return Ok(Progress::stopped_at(Stopped::ChunkEnd));
                }
            }
        };
        // A dictionary page is a required PLAIN page of the column's values, so it is
        // read out as one, converted as any PLAIN page is.
        let row_count = page.rows_left();
        // A dictionary has no levels, so `batch_target` turns away every ancestor.
        let target = batch_target(output, decode, 0, row_count)?;
        debug_assert!(target.ancestors.is_empty());
        let mut batch = Batch {
            rows: 0,
            nulls: 0,
            values_size: 0,
            stopped: Stopped::Done,
        };
        if row_count > 0 {
            let mut context = PrepareContext {
                stored_form: shape.stored_form,
                definition_level_max: 0,
                codecs,
                scratch: &mut self.scratch,
                delta_byte_array: &mut self.delta_byte_array,
            };
            match page.read(bytes, &mut context, decode, target, &self.dictionary)? {
                Ok(step) => {
                    batch.rows = step.rows;
                    batch.values_size = step.bytes_written as u64;
                    if let Some(needed) = step.output_full_needed {
                        batch.stopped = Stopped::OutputFull { needed };
                    }
                }
                Err(stop) => batch.stopped = stop,
            }
        }
        // The page stays pending until its last entry is read out. Until then no data
        // page is prepared (`read` needs the dictionary first), so a compressed page's
        // decompressed bytes stay in the scratch between calls.
        self.dict_state = if page.rows_left() == 0 {
            DictionaryState::Ready {
                entry_count: page.value_count(),
            }
        } else {
            DictionaryState::Pending(page)
        };
        Ok(append_batch(output, false, &batch))
    }

    /// Decodes up to `row_count` rows into `output`, after the rows already in it,
    /// crossing from page to page as needed.
    ///
    /// `bytes` must hold the same bytes of the file on every call for one chunk. The
    /// call stops early, and says why, at the end of the chunk, when `bytes` does not
    /// hold what comes next, or (for variable-width `BYTE_ARRAY` columns) when `output`'s
    /// values buffer does not have room for the next string; the rows it wrote stay
    /// written.
    ///
    /// When [`is_dictionary_codes`](Self::is_dictionary_codes) is `true`,
    /// [`read_dictionary`](Self::read_dictionary) must finish first; `read` then writes
    /// compact unsigned integer codes (`1`, `2`, or `4` bytes per row) into
    /// `output.values` without requiring `output.offsets`.
    ///
    /// When optional ancestor struct validity outputs are attached via
    /// [`ColumnOutput::with_ancestors`], every ancestor bitmap is filled in the same pass
    /// over definition levels, appending at `output.row_count()` and accumulating each
    /// ancestor's [`null_count`](super::AncestorValidity::null_count). Every threshold must be
    /// in `1..=chunk.definition_level_max()`, and every bitmap must hold
    /// `output.row_count() + row_count` bits.
    ///
    /// # Errors
    ///
    /// Returns an error if [`read_dictionary`](Self::read_dictionary) has not finished in
    /// dictionary-codes mode, if `output` lacks required offsets or validity buffers or
    /// cannot hold the rows asked for, in its buffers or past a `u32` of rows
    /// ([`ReadError::RowsBeyondLimit`]), or if a variable-width column is read into an
    /// output already holding more value bytes than an offset reaches
    /// ([`ReadError::ValuesBeyondOffsets`]) (in each case nothing is read), if an attached
    /// [`AncestorValidity`](super::AncestorValidity) has an out-of-range threshold
    /// ([`ReadError::InvalidAncestorThreshold`]) or an undersized bitmap
    /// ([`ReadError::AncestorValidityTooSmall`]), if a `BYTE_ARRAY` value contains
    /// invalid UTF-8 when [`ReadOptions::validate_utf8`] is enabled, if a `BYTE_ARRAY`
    /// decimal is too long for its integer ([`ReadError::DecimalTooWide`]), or if a page
    /// is malformed, fails its checksum, or uses something Parkay does not read yet.
    /// After a page error the chunk cannot be read further.
    pub fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_, '_>,
        row_count: u32,
    ) -> Result<Progress, ReadError> {
        let Some(shape) = self.chunk else {
            return Ok(empty_reader_progress(row_count));
        };
        let codes_decode = if self.dictionary_codes {
            let DictionaryState::Ready { entry_count } = self.dict_state else {
                return Err(ReadError::DictionaryNotRead);
            };
            Some(CodesDecode {
                dictionary_value_count: entry_count,
                code_width: CodeWidth::for_dict_len(entry_count),
            })
        } else {
            None
        };
        let decode = Decode {
            values: shape.values_decode,
            codes: codes_decode,
        };
        let target = batch_target(output, decode, shape.definition_level_max, row_count)?;
        let batch = self.read_pages(bytes, codecs, shape, decode, target)?;
        Ok(append_batch(output, shape.nullable(), &batch))
    }

    /// The one page loop of `read`, for every value kind and encoding: it finds pages and
    /// hands each the part of `target` its rows go to. What differs between kinds is in
    /// `decode`, which the page branches on once per step.
    fn read_pages(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        shape: ChunkShape,
        decode: Decode,
        target: Target<'_, '_>,
    ) -> Result<Batch, ReadError> {
        // The same for every step, so it is found once.
        let values_layout = decode.values_layout();
        let Target {
            mut values,
            mut offsets,
            mut validity,
            ancestors,
            bit_offset,
            mut base_offset,
            row_count,
        } = target;
        let mut rows = 0_u32;
        let mut nulls = 0_u32;
        let mut values_size = 0_u64;
        // Bounded: every pass reads at least one row, loads the dictionary or starts a
        // page (after which the next pass reads from it), or leaves the loop.
        let stopped = loop {
            if rows == row_count {
                break Stopped::Done;
            }
            // A dictionary page that a skip passed, or that the pass before this one
            // found, is loaded before any page is prepared: a dictionary-encoded page
            // needs it, and loading may use the scratch a prepared page would occupy.
            if let DictionaryState::Pending(page) = self.dict_state {
                if let Some(stop) = self.load_dictionary(page, bytes, codecs, shape)? {
                    break stop;
                }
                continue;
            }
            // The page is used in place: copying it out of `self.page` and back each
            // batch cost about 1% of `int32` reads.
            let Some(page) = &mut self.page else {
                if let Some(stop) = self.next_page(bytes, shape)? {
                    break stop;
                }
                continue;
            };
            let wanted = (row_count - rows).min(page.rows_left());
            let (step_values_size, step_offsets_size) = match values_layout {
                // Rows back to back: a step is handed exactly its rows' bytes.
                ValuesLayout::Fixed { value_size } => (wanted as usize * value_size as usize, 0),
                // Rows share bytes, so a step is handed the whole bitmap and finds its
                // rows at `Target::bit_offset`, as it finds their validity.
                ValuesLayout::Bitmap => (values.len(), 0),
                // A step is handed all the room left, and a 4-byte offset a row.
                ValuesLayout::Variable => (values.len(), wanted as usize * 4),
            };
            let mut context = PrepareContext {
                stored_form: shape.stored_form,
                definition_level_max: shape.definition_level_max,
                codecs,
                scratch: &mut self.scratch,
                delta_byte_array: &mut self.delta_byte_array,
            };
            let step_target = Target {
                values: &mut values[..step_values_size],
                offsets: &mut offsets[..step_offsets_size],
                validity: validity.as_deref_mut(),
                ancestors: &mut *ancestors,
                bit_offset: bit_offset + rows as usize,
                base_offset,
                row_count: wanted,
            };
            let step =
                match page.read(bytes, &mut context, decode, step_target, &self.dictionary)? {
                    Ok(step) => step,
                    Err(stop) => break stop,
                };
            if page.rows_left() == 0 {
                self.page = None;
            }
            rows += step.rows;
            nulls += step.rows - step.valid;
            values_size += step.bytes_written as u64;
            // Only byte arrays read the base offset, and their bytes are capped at
            // `i32::MAX` in all. Fixed-width steps can sum past a `u32` (a few rows of a
            // very wide `FIXED_LEN_BYTE_ARRAY` do), so the sum wraps rather than overflows.
            base_offset = base_offset.wrapping_add(step.bytes_written as u32);
            if let Some(needed) = step.output_full_needed {
                break Stopped::OutputFull { needed };
            }
            values = &mut std::mem::take(&mut values)[step.bytes_written..];
            offsets = &mut std::mem::take(&mut offsets)[step_offsets_size..];
        };
        // A bitmap's rows share bytes, so its steps report none: what it grew by follows
        // from the rows, and summed over calls is exactly the bytes that hold them.
        if values_layout == ValuesLayout::Bitmap {
            values_size =
                bitmap_size(bit_offset as u64 + u64::from(rows)) - bitmap_size(bit_offset as u64);
        }
        Ok(Batch {
            rows,
            nulls,
            values_size,
            stopped,
        })
    }

    /// Passes over up to `row_count` rows without decoding them.
    ///
    /// A skip reads page headers and nothing else: no page body is fetched, checksummed,
    /// or decompressed, and the dictionary page is passed over, so `bytes` need only hold
    /// the headers. Rows skipped partway into a page are counted, and the page's decoders
    /// catch up when a later `read` needs that page. A page that is malformed past its
    /// header, or fails its checksum, is therefore reported by that `read`, and never if
    /// the rest of the page is skipped too.
    ///
    /// # Errors
    ///
    /// Returns an error if a page header is malformed or uses something Parkay does not
    /// read yet. After a page error the chunk cannot be read further.
    pub fn skip(&mut self, bytes: ChunkBytes<'_>, row_count: u32) -> Result<Progress, ReadError> {
        let Some(shape) = self.chunk else {
            return Ok(empty_reader_progress(row_count));
        };
        let mut rows = 0_u32;
        // Bounded: every pass skips at least one row, starts a page, or leaves the loop.
        let stopped = loop {
            if rows == row_count {
                break Stopped::Done;
            }
            let Some(page) = &mut self.page else {
                if let Some(stop) = self.next_page(bytes, shape)? {
                    break stop;
                }
                continue;
            };
            let count = (row_count - rows).min(page.rows_left());
            if count == page.rows_left() {
                self.page = None;
            } else {
                page.skip(count);
            }
            rows += count;
        };
        Ok(Progress {
            row_count: rows,
            null_count: 0,
            stopped,
        })
    }

    /// Loads the chunk's dictionary page for materialized reads.
    ///
    /// Kept out of line: it runs once per chunk, inside the per-batch loop of `read`.
    #[inline(never)]
    fn load_dictionary(
        &mut self,
        page: ActivePage,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        shape: ChunkShape,
    ) -> Result<Option<Stopped>, ReadError> {
        let mut context = PrepareContext {
            stored_form: shape.stored_form,
            definition_level_max: 0,
            codecs,
            scratch: &mut self.scratch,
            delta_byte_array: &mut self.delta_byte_array,
        };
        // The dictionary is read as a PLAIN page is, so converted entries are stored in
        // their output form and gathered as they are.
        let stop = load_dictionary_page(
            &mut self.dictionary,
            page,
            bytes,
            shape.values_decode,
            &mut context,
        )?;
        if stop.is_none() {
            self.dict_state = DictionaryState::Ready {
                entry_count: page.value_count(),
            };
        }
        Ok(stop)
    }

    /// Starts the next non-empty data page into `self.page`, passing over empty, index,
    /// and dictionary pages, or returns why progress must stop.
    ///
    /// Kept out of line so header decoding stays out of the per-batch loops of `read`
    /// and `skip`.
    #[inline(never)]
    fn next_page(
        &mut self,
        bytes: ChunkBytes<'_>,
        shape: ChunkShape,
    ) -> Result<Option<Stopped>, ReadError> {
        // Bounded: every pass consumes a page header or leaves.
        while self.page.is_none() {
            if self.value_count_left == 0 {
                return Ok(Some(Stopped::ChunkEnd));
            }
            if let Some(stop) = self.page_begin(bytes, shape)? {
                return Ok(Some(stop));
            }
        }
        Ok(None)
    }

    /// Decodes the header at `self.position` and moves past its page: a non-empty data
    /// page becomes `self.page`, a dictionary page is recorded as pending, and index and
    /// empty pages are passed over. No page body is touched.
    ///
    /// Leaves `self.position` unchanged when header bytes are missing.
    fn page_begin(
        &mut self,
        bytes: ChunkBytes<'_>,
        shape: ChunkShape,
    ) -> Result<Option<Stopped>, ReadError> {
        debug_assert!(self.page.is_none());
        debug_assert!(self.position <= self.chunk_end);
        let offset = self.position;
        let chunk_size_left = self.chunk_end - self.position;
        if chunk_size_left == 0 {
            return Err(ReadError::ValuesMissing {
                left: self.value_count_left,
            });
        }
        let input = bytes.from(self.position);
        let Some(frame) = page_frame(input, chunk_size_left, &self.limits)
            .map_err(|source| ReadError::Page { offset, source })?
        else {
            let fetch_size = HEADER_FETCH_SIZE_MIN.max((input.len() as u64).saturating_mul(2));
            return Ok(Some(Stopped::MissingBytes {
                start: self.position,
                end: self.position + fetch_size.min(chunk_size_left),
            }));
        };
        let header = frame.header;
        let body = StoredBody {
            page_offset: offset,
            offset: offset + u64::from(frame.header_size),
            size: header.compressed_size,
            crc: if self.options.verify_checksums() {
                header.crc
            } else {
                None
            },
        };
        let next_page_offset = body.offset + u64::from(body.size);
        debug_assert!(next_page_offset <= self.chunk_end);

        match parse_page_header(&header, body, shape)? {
            ParsedHeader::Index => {}
            ParsedHeader::Dictionary { value_count, page } => {
                if !matches!(self.dict_state, DictionaryState::None) || self.seen_data_page {
                    return Err(ReadError::UnexpectedDictionary { offset });
                }
                self.dict_state = DictionaryState::Pending(ActivePage::new(value_count, page));
            }
            ParsedHeader::Data { value_count, page } => {
                let is_dictionary_encoded = matches!(page.encoding, PageEncoding::Dictionary(_));
                let needs_dictionary = self.dictionary_codes || is_dictionary_encoded;
                if needs_dictionary && matches!(self.dict_state, DictionaryState::None) {
                    return Err(ReadError::DictionaryMissing { offset });
                }
                if self.dictionary_codes && !is_dictionary_encoded {
                    return Err(ReadError::DictionaryFallback { offset });
                }
                if u64::from(value_count) > self.value_count_left {
                    return Err(ReadError::ValueCount {
                        offset,
                        found: value_count,
                        left: self.value_count_left,
                    });
                }
                self.seen_data_page = true;
                self.value_count_left -= u64::from(value_count);
                if value_count > 0 {
                    self.page = Some(ActivePage::new(value_count, page));
                }
            }
        }
        self.position = next_page_offset;
        Ok(None)
    }
}

/// Adds what `batch` wrote to `output`'s counts, and reports it.
fn append_batch(output: &mut ColumnOutput<'_, '_>, nullable: bool, batch: &Batch) -> Progress {
    // A required column's validity, if the caller passed one, is filled once here, not
    // page by page.
    if !nullable && let Some(validity) = output.validity.as_deref_mut() {
        fill_bits(validity, output.row_count as usize, batch.rows, true);
    }
    output.row_count += batch.rows;
    output.null_count += batch.nulls;
    output.values_size += batch.values_size;
    Progress {
        row_count: batch.rows,
        null_count: batch.nulls,
        stopped: batch.stopped,
    }
}

/// Checks that `output` (including any attached ancestors) can take `row_count` more rows
/// of what `decode` writes, and returns the part of `output`'s buffers those rows go to,
/// its ancestors' bitmaps included.
fn batch_target<'a, 'b>(
    output: &'a mut ColumnOutput<'_, 'b>,
    decode: Decode,
    definition_level_max: u8,
    row_count: u32,
) -> Result<Target<'a, 'b>, ReadError> {
    let nullable = definition_level_max > 0;
    if nullable && output.validity.is_none() {
        return Err(ReadError::ValidityMissing);
    }
    // The one place the `u32` row count is enforced: past it, the buffers' sizes below
    // are reported as they are rather than capped.
    let total_rows = u64::from(output.row_count) + u64::from(row_count);
    if total_rows > u64::from(u32::MAX) {
        return Err(ReadError::RowsBeyondLimit { rows: total_rows });
    }
    let (values, offsets, base_offset): (&mut [u8], &mut [u8], u32) =
        match (decode.values_layout(), output.offsets.as_deref_mut()) {
            (ValuesLayout::Fixed { value_size }, _) => {
                let values = slice_values_batch_stride(
                    output.values,
                    output.row_count,
                    row_count,
                    value_size,
                )?;
                (values, &mut [], 0)
            }
            (ValuesLayout::Bitmap, _) => {
                let values = slice_values_batch_bits(output.values, output.row_count, row_count)?;
                (values, &mut [], 0)
            }
            (ValuesLayout::Variable, Some(offsets)) => {
                let offsets = slice_offsets_batch(offsets, output.row_count, row_count)?;
                let (values, base_offset) =
                    slice_byte_array_values(output.values, output.values_size)?;
                (values, offsets, base_offset)
            }
            (ValuesLayout::Variable, None) => return Err(ReadError::OffsetsMissing),
        };
    if let Some(validity) = output.validity.as_deref() {
        check_validity_len(validity, total_rows)?;
    }
    let needed_bitmap_size = bitmap_size(total_rows);
    for (index, ancestor) in output.ancestors.iter().enumerate() {
        let index = index as u64;
        if ancestor.threshold == 0 || ancestor.threshold > definition_level_max {
            return Err(ReadError::InvalidAncestorThreshold {
                index,
                threshold: ancestor.threshold,
                max: definition_level_max,
            });
        }
        let found = ancestor.bitmap.len() as u64;
        if needed_bitmap_size > found {
            return Err(ReadError::AncestorValidityTooSmall {
                index,
                threshold: ancestor.threshold,
                needed: needed_bitmap_size,
                found,
            });
        }
    }
    Ok(Target {
        values,
        offsets,
        // A required column's validity is filled by `append_batch`.
        validity: if nullable {
            output.validity.as_deref_mut()
        } else {
            None
        },
        ancestors: output.ancestors,
        bit_offset: output.row_count as usize,
        base_offset,
        row_count,
    })
}

/// Progress returned by `read` or `skip` before [`ColumnReader::begin`] has been called.
const fn empty_reader_progress(row_count: u32) -> Progress {
    Progress::stopped_at(if row_count == 0 {
        Stopped::Done
    } else {
        Stopped::ChunkEnd
    })
}

/// Validates that `values` can hold `initial_row_count + row_count` elements of byte
/// width `stride` and returns the mutable slice for the new batch.
fn slice_values_batch_stride(
    values: &mut [u8],
    initial_row_count: u32,
    row_count: u32,
    stride: u32,
) -> Result<&mut [u8], ReadError> {
    let total_rows = u64::from(initial_row_count) + u64::from(row_count);
    let needed = total_rows * u64::from(stride);
    let found = values.len() as u64;
    if needed > found {
        return Err(ReadError::OutputTooSmall { needed, found });
    }
    let stride_usize = stride as usize;
    let batch_start = initial_row_count as usize * stride_usize;
    let batch_size = row_count as usize * stride_usize;
    Ok(&mut values[batch_start..batch_start + batch_size])
}

/// The bytes of a bitmap that hold `row_count` rows, a bit each.
const fn bitmap_size(row_count: u64) -> u64 {
    row_count.div_ceil(8)
}

/// Validates that the bitmap `values` can hold `initial_row_count + row_count` rows, a bit
/// each, and returns it through the batch's last row: rows share bytes, so every step is
/// handed the whole bitmap.
fn slice_values_batch_bits(
    values: &mut [u8],
    initial_row_count: u32,
    row_count: u32,
) -> Result<&mut [u8], ReadError> {
    let total_rows = u64::from(initial_row_count) + u64::from(row_count);
    let needed = bitmap_size(total_rows);
    let found = values.len() as u64;
    if needed > found {
        return Err(ReadError::OutputTooSmall { needed, found });
    }
    Ok(&mut values[..needed as usize])
}

/// Slices the appendable tail of `values` starting at `values_size`, capped so 32-bit
/// Arrow offsets never exceed `i32::MAX`, and returns `(append_slice, base_offset)`.
///
/// # Errors
///
/// Returns [`ReadError::ValuesBeyondOffsets`] if `values_size` is past `i32::MAX`: byte
/// array batches never write past it, so the output was filled by fixed-width reads.
fn slice_byte_array_values(
    values: &mut [u8],
    values_size: u64,
) -> Result<(&mut [u8], u32), ReadError> {
    let offset_max = i32::MAX.cast_unsigned();
    if values_size > u64::from(offset_max) {
        return Err(ReadError::ValuesBeyondOffsets { values_size });
    }
    // At most `i32::MAX`, just checked.
    let base_offset = values_size as u32;
    let start = (base_offset as usize).min(values.len());
    let room = ((offset_max - base_offset) as usize).min(values.len() - start);
    Ok((&mut values[start..start + room], base_offset))
}

/// Validates that `offsets` can hold `(initial_row_count + row_count + 1) * 4` bytes,
/// initializes the leading `0` offset when `initial_row_count == 0`, and returns the
/// mutable slice for the `row_count` ending offsets of this call.
fn slice_offsets_batch(
    offsets: &mut [u8],
    initial_row_count: u32,
    row_count: u32,
) -> Result<&mut [u8], ReadError> {
    let total_rows = u64::from(initial_row_count) + u64::from(row_count);
    let needed = (total_rows + 1) * 4;
    let found = offsets.len() as u64;
    if needed > found {
        return Err(ReadError::OffsetsTooSmall { needed, found });
    }
    if initial_row_count == 0 {
        offsets[..4].copy_from_slice(&0_i32.to_le_bytes());
    }
    let batch_start = (initial_row_count as usize + 1) * 4;
    let batch_size = row_count as usize * 4;
    Ok(&mut offsets[batch_start..batch_start + batch_size])
}

/// Validates that `validity` has enough bits for `total_rows`.
const fn check_validity_len(validity: &[u8], total_rows: u64) -> Result<(), ReadError> {
    let needed = bitmap_size(total_rows);
    let found = validity.len() as u64;
    if needed > found {
        return Err(ReadError::ValidityTooSmall { needed, found });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::chunk::TypeEncodings;
    use crate::column::layout::{Conversion, DecimalWidth, StoredForm, ValueForm};
    use crate::column::output::AncestorValidity;
    use crate::encoding::ValueWidth;
    use crate::encoding::delta_binary_packed::DeltaValueType;
    use crate::errors::{PageError, RleError};
    use crate::page::Codec;
    use crate::thrift::test_support::{Value, encoded};

    /// An output that fixed-width reads filled past an Arrow offset's reach cannot take
    /// byte arrays: an error, where the base offset used to be clamped.
    #[test]
    fn byte_array_values_past_an_offset_are_an_error() {
        let mut values = [0_u8; 8];
        let offset_max = u64::from(i32::MAX.cast_unsigned());
        assert!(matches!(
            slice_byte_array_values(&mut values, offset_max + 1),
            Err(ReadError::ValuesBeyondOffsets { values_size }) if values_size == offset_max + 1
        ));
        let (full_tail, full_offset) = slice_byte_array_values(&mut values, offset_max).unwrap();
        assert_eq!(full_offset, i32::MAX.cast_unsigned());
        assert_eq!(full_tail.len(), 0);
        let (tail, base_offset) = slice_byte_array_values(&mut values, 3).unwrap();
        assert_eq!(base_offset, 3);
        assert_eq!(tail.len(), 5);
    }

    struct V2HeaderSpec {
        value_count: i32,
        null_count: i32,
        def_levels_size: i32,
        encoding: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        is_compressed: bool,
        crc: Option<u32>,
    }

    fn v2_page_header(
        value_count: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        is_compressed: bool,
        crc: Option<u32>,
    ) -> Vec<u8> {
        v2_encoded_page_header(&V2HeaderSpec {
            value_count,
            null_count: 0,
            def_levels_size: 0,
            encoding: 0, // PLAIN
            uncompressed_size,
            compressed_size,
            is_compressed,
            crc,
        })
    }

    fn v2_nullable_page_header(
        value_count: i32,
        null_count: i32,
        def_levels_size: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        is_compressed: bool,
        crc: Option<u32>,
    ) -> Vec<u8> {
        v2_encoded_page_header(&V2HeaderSpec {
            value_count,
            null_count,
            def_levels_size,
            encoding: 0, // PLAIN
            uncompressed_size,
            compressed_size,
            is_compressed,
            crc,
        })
    }

    fn v2_encoded_page_header(spec: &V2HeaderSpec) -> Vec<u8> {
        let data_v2 = vec![
            (1, Value::I32(spec.value_count)),
            (2, Value::I32(spec.null_count)),
            (3, Value::I32(spec.value_count)),
            (4, Value::I32(spec.encoding)),
            (5, Value::I32(spec.def_levels_size)),
            (6, Value::I32(0)),
            (7, Value::Bool(spec.is_compressed)),
        ];
        let mut fields = vec![
            (1, Value::I32(3)), // DATA_PAGE_V2
            (2, Value::I32(spec.uncompressed_size)),
            (3, Value::I32(spec.compressed_size)),
        ];
        if let Some(crc) = spec.crc {
            fields.push((4, Value::I32(crc.cast_signed())));
        }
        fields.push((8, Value::Struct(data_v2)));
        encoded(&Value::Struct(fields))
    }

    fn dict_page_header(
        value_count: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        encoding: i32,
        crc: Option<u32>,
    ) -> Vec<u8> {
        let dict_hdr = vec![(1, Value::I32(value_count)), (2, Value::I32(encoding))];
        let mut fields = vec![
            (1, Value::I32(2)), // DICTIONARY_PAGE
            (2, Value::I32(uncompressed_size)),
            (3, Value::I32(compressed_size)),
        ];
        if let Some(crc) = crc {
            fields.push((4, Value::I32(crc.cast_signed())));
        }
        fields.push((7, Value::Struct(dict_hdr)));
        encoded(&Value::Struct(fields))
    }

    impl ColumnReader {
        fn shape_mut(&mut self) -> &mut ChunkShape {
            self.chunk.as_mut().unwrap()
        }

        fn set_value_form(&mut self, value_form: ValueForm) {
            let validate_utf8 = self.options.validate_utf8();
            let shape = self.shape_mut();
            shape.stored_form = value_form.stored_form();
            shape.values_decode = ValuesDecode::new(value_form, validate_utf8);
            shape.type_encodings = match value_form {
                ValueForm::AsStored(StoredForm::ByteArray)
                | ValueForm::Converted(
                    Conversion::DecimalFromByteArray { .. } | Conversion::DecimalFromFixed { .. },
                ) => TypeEncodings::DeltaByteArray,
                ValueForm::AsStored(StoredForm::Bits | StoredForm::Fixed(_))
                | ValueForm::Converted(Conversion::Int96ToNanoseconds) => TypeEncodings::None,
            };
        }
    }

    fn reader_for_raw_chunk(
        chunk_len: usize,
        value_count: u64,
        codec: Option<Codec>,
    ) -> ColumnReader {
        ColumnReader {
            position: 0,
            chunk_end: chunk_len as u64,
            value_count_left: value_count,
            chunk: Some(ChunkShape {
                stored_form: StoredForm::Fixed(ValueWidth::new(4).unwrap()),
                values_decode: ValuesDecode::Fixed(ValueWidth::new(4).unwrap()),
                type_encodings: TypeEncodings::DeltaBinaryPacked(DeltaValueType::Int32),
                definition_level_max: 0,
                codec,
            }),
            dictionary_codes: false,
            seen_data_page: false,
            options: ReadOptions::new(),
            limits: Limits::new(),
            dict_state: DictionaryState::None,
            page: None,
            scratch: Vec::new(),
            dictionary: DictionaryBuffer::default(),
            delta_byte_array: DeltaByteArrayState::default(),
        }
    }

    fn header_plus(header_len: u64, extra: usize) -> usize {
        usize::try_from(header_len).unwrap() + extra
    }

    #[test]
    fn v2_page_with_is_compressed_false_in_snappy_chunk_is_read_in_place() {
        let values = [10_i32, -20, 30, 40];
        let body: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut chunk = v2_page_header(4, 16, 16, false, None);
        chunk.extend_from_slice(&body);

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, Some(Codec::Snappy));
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut output = ColumnOutput::new(&mut batch);
        let progress = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4)
            .unwrap();
        assert_eq!(
            (
                progress.row_count(),
                progress.null_count(),
                progress.stopped()
            ),
            (4, 0, Stopped::Done)
        );
        assert_eq!(batch, body.as_slice());
        assert_eq!(reader.scratch, [0_u8; 0]);
    }

    #[test]
    fn row_count_overflowing_u32_is_rejected_without_panicking() {
        let mut reader = reader_for_raw_chunk(0, 0, None);
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut output = ColumnOutput {
            values: &mut batch,
            offsets: None,
            validity: None,
            ancestors: &mut [],
            row_count: u32::MAX - 1,
            null_count: 0,
            values_size: 0,
        };
        assert_eq!(
            reader.read(ChunkBytes::new(&[], 0), &mut codecs, &mut output, 2),
            Err(ReadError::RowsBeyondLimit {
                rows: u64::from(u32::MAX) + 1,
            })
        );
    }

    #[test]
    fn a_bitmap_output_is_capped_at_u32_max_rows() {
        let mut chunk = v2_page_header(8, 1, 1, false, None);
        chunk.push(0xFF);
        let mut reader = reader_for_raw_chunk(chunk.len(), 8, None);
        reader.set_value_form(ValueForm::AsStored(StoredForm::Bits));
        let mut values = [0_u8; 4];
        let mut output = ColumnOutput {
            values: &mut values,
            offsets: None,
            validity: None,
            ancestors: &mut [],
            row_count: u32::MAX - 1,
            null_count: 0,
            values_size: 0,
        };
        assert_eq!(
            reader.read(
                ChunkBytes::new(&chunk, 0),
                &mut Codecs::new(),
                &mut output,
                2
            ),
            Err(ReadError::RowsBeyondLimit {
                rows: u64::from(u32::MAX) + 1,
            })
        );
    }

    #[test]
    fn v2_all_valid_compressed_nullable_page_decompresses_straight_into_output() {
        let values: Vec<u8> = [11_i32, 22, 33, 44]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let compressed = snap::raw::Encoder::new().compress_vec(&values).unwrap();
        let def_levels = [8_u8, 1];
        let uncompressed_size = i32::try_from(def_levels.len() + values.len()).unwrap();
        let compressed_size = i32::try_from(def_levels.len() + compressed.len()).unwrap();
        let mut body = Vec::new();
        body.extend_from_slice(&def_levels);
        body.extend_from_slice(&compressed);
        let crc = crc32fast::hash(&body);

        let mut chunk =
            v2_nullable_page_header(4, 0, 2, uncompressed_size, compressed_size, true, Some(crc));
        chunk.extend_from_slice(&body);

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, Some(Codec::Snappy));
        reader.shape_mut().definition_level_max = 1;
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut validity = [0_u8; 1];
        let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
        let progress = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4)
            .unwrap();
        assert_eq!(
            (
                progress.row_count(),
                progress.null_count(),
                progress.stopped()
            ),
            (4, 0, Stopped::Done)
        );
        assert_eq!(batch, values.as_slice());
        assert_eq!(validity, [0b0000_1111]);
        assert!(
            reader.scratch.is_empty(),
            "direct path must not grow scratch"
        );
    }

    #[test]
    fn v2_all_valid_compressed_nested_page_decompresses_direct_and_fills_ancestors() {
        let values: Vec<u8> = [11_i32, 22, 33, 44]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let compressed = snap::raw::Encoder::new().compress_vec(&values).unwrap();
        // Repeated run of 4 copies of definition level 3 (`definition_level_max == 3`, `bit_width == 2`).
        let def_levels = [8_u8, 3];
        let uncompressed_size = i32::try_from(def_levels.len() + values.len()).unwrap();
        let compressed_size = i32::try_from(def_levels.len() + compressed.len()).unwrap();
        let mut body = Vec::new();
        body.extend_from_slice(&def_levels);
        body.extend_from_slice(&compressed);

        let mut chunk =
            v2_nullable_page_header(4, 0, 2, uncompressed_size, compressed_size, true, None);
        chunk.extend_from_slice(&body);

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, Some(Codec::Snappy));
        reader.shape_mut().definition_level_max = 3;
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut validity = [0_u8; 1];
        let mut ancestor_1_bitmap = [0_u8; 1];
        let mut ancestor_2_bitmap = [0_u8; 1];
        let mut ancestors = [
            AncestorValidity::new(1, &mut ancestor_1_bitmap),
            AncestorValidity::new(2, &mut ancestor_2_bitmap),
        ];
        {
            let mut output = ColumnOutput::new(&mut batch)
                .with_validity(&mut validity)
                .with_ancestors(&mut ancestors);
            let progress = reader
                .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4)
                .unwrap();
            assert_eq!(
                (
                    progress.row_count(),
                    progress.null_count(),
                    progress.stopped()
                ),
                (4, 0, Stopped::Done)
            );
            assert_eq!(output.ancestors()[0].null_count(), 0);
            assert_eq!(output.ancestors()[1].null_count(), 0);
        }
        assert_eq!(ancestors[0].null_count(), 0);
        assert_eq!(ancestors[1].null_count(), 0);
        assert_eq!(batch, values.as_slice());
        assert_eq!(validity, [0b0000_1111]);
        assert_eq!(ancestor_1_bitmap, [0b0000_1111]);
        assert_eq!(ancestor_2_bitmap, [0b0000_1111]);
        assert!(
            reader.scratch.is_empty(),
            "direct path must not grow scratch"
        );
    }

    #[test]
    fn stored_page_crc_requires_full_page_and_checks_after_partial_skip() {
        let plain: Vec<u8> = [10_i32, 20, 30, 40]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let good_crc = crc32fast::hash(&plain);
        let header = v2_page_header(4, 16, 16, false, Some(good_crc));
        let body_start = header.len() as u64;
        let mut chunk = header;
        chunk.extend_from_slice(&plain);

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, None);
        let mut codecs = Codecs::new();
        let mut batch = [0xCC_u8; 8];
        let mut output = ColumnOutput::new(&mut batch);
        let short = &chunk[..header_plus(body_start, 8)];
        let progress = reader
            .read(ChunkBytes::new(short, 0), &mut codecs, &mut output, 2)
            .unwrap();
        assert_eq!(
            (progress.row_count(), progress.stopped()),
            (
                0,
                Stopped::MissingBytes {
                    start: body_start,
                    end: body_start + 16,
                }
            )
        );
        assert_eq!(batch, [0xCC_u8; 8]);

        let mut output1 = ColumnOutput::new(&mut batch);
        let p1 = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output1, 2)
            .unwrap();
        assert_eq!((p1.row_count(), p1.stopped()), (2, Stopped::Done));
        assert_eq!(&batch, &plain[..8]);
        assert!(reader.page.is_some_and(|page| page.rows_left() == 2));

        let mut batch2 = [0_u8; 8];
        let mut output2 = ColumnOutput::new(&mut batch2);
        let p2 = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output2, 2)
            .unwrap();
        assert_eq!((p2.row_count(), p2.stopped()), (2, Stopped::Done));
        assert_eq!(&batch2, &plain[8..]);
        assert_eq!(reader.page, None);

        let mut bad_prefix = chunk.clone();
        bad_prefix[usize::try_from(body_start).unwrap()] ^= 0x01;
        let expected_found = crc32fast::hash(&bad_prefix[usize::try_from(body_start).unwrap()..]);
        let mut partial_reader = reader_for_raw_chunk(bad_prefix.len(), 4, None);
        let partial_skip = partial_reader
            .skip(ChunkBytes::new(&bad_prefix, 0), 2)
            .unwrap();
        assert_eq!(
            (partial_skip.row_count(), partial_skip.stopped()),
            (2, Stopped::Done)
        );
        let mut tail = [0xBB_u8; 8];
        let mut tail_out = ColumnOutput::new(&mut tail);
        assert_eq!(
            partial_reader.read(
                ChunkBytes::new(&bad_prefix, 0),
                &mut codecs,
                &mut tail_out,
                2
            ),
            Err(ReadError::Page {
                offset: 0,
                source: PageError::Checksum {
                    expected: good_crc,
                    found: expected_found,
                },
            })
        );
        assert_eq!(tail, [0xBB_u8; 8]);
    }

    #[test]
    fn byte_array_32_bit_offset_cap_triggers_output_full() {
        let mut body = Vec::new();
        body.extend_from_slice(&4_u32.to_le_bytes());
        body.extend_from_slice(b"abcd");
        let mut chunk = v2_page_header(1, 8, 8, false, None);
        chunk.extend_from_slice(&body);

        let mut reader = reader_for_raw_chunk(chunk.len(), 1, None);
        reader.set_value_form(ValueForm::AsStored(StoredForm::ByteArray));
        let mut codecs = Codecs::new();
        let mut values = [0_u8; 16];
        let mut offsets = [0_u8; 12];
        let mut output = ColumnOutput {
            values: &mut values,
            offsets: Some(&mut offsets),
            validity: None,
            ancestors: &mut [],
            row_count: 1,
            null_count: 0,
            values_size: (i32::MAX as u64) - 2,
        };
        let progress = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 1)
            .unwrap();
        assert_eq!(
            progress,
            Progress {
                row_count: 0,
                null_count: 0,
                stopped: Stopped::OutputFull { needed: 4 },
            }
        );
    }

    #[test]
    fn skipping_through_a_page_in_pieces_never_touches_its_body() {
        // A compressed page whose body is not valid Snappy and does not match its
        // checksum, followed by a good page.
        let garbage = [0xFF_u8; 6];
        let mut chunk = v2_page_header(4, 16, 6, true, Some(1));
        let header_size = chunk.len();
        chunk.extend_from_slice(&garbage);
        let good: Vec<u8> = [5_i32, 6]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        chunk.extend_from_slice(&v2_page_header(2, 8, 8, false, None));
        chunk.extend_from_slice(&good);

        let mut codecs = Codecs::new();
        for pieces in [&[4_u32][..], &[1, 3], &[1, 1, 2], &[3, 1]] {
            let mut reader = reader_for_raw_chunk(chunk.len(), 6, Some(Codec::Snappy));
            for &count in pieces {
                // Only the header of the page being skipped is passed.
                let skipped = reader
                    .skip(ChunkBytes::new(&chunk[..header_size], 0), count)
                    .unwrap();
                assert_eq!(
                    (skipped.row_count(), skipped.stopped()),
                    (count, Stopped::Done)
                );
            }
            assert_eq!(reader.scratch, [0_u8; 0]);
            let mut batch = [0_u8; 8];
            let mut output = ColumnOutput::new(&mut batch);
            let progress = reader
                .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 2)
                .unwrap();
            assert_eq!(
                (progress.row_count(), progress.stopped()),
                (2, Stopped::Done)
            );
            assert_eq!(batch, good.as_slice());
        }
    }

    #[test]
    fn an_empty_dictionary_of_very_wide_values_allocates_nothing() {
        // A `FIXED_LEN_BYTE_ARRAY` whose schema says 1 MiB a value (as it could say 4 GiB),
        // with a dictionary of no entries and a page that looks one up.
        let width = 1 << 20;
        let mut chunk = dict_page_header(0, 0, 0, 0, None);
        let data_page_offset = chunk.len() as u64;
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 1,
            null_count: 0,
            def_levels_size: 0,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 1,
            compressed_size: 1,
            is_compressed: false,
            crc: None,
        }));
        chunk.push(0); // An index bit width of 0: every index is 0.
        let mut reader = reader_for_raw_chunk(chunk.len(), 1, None);
        reader.set_value_form(ValueForm::AsStored(StoredForm::Fixed(
            ValueWidth::new(width).unwrap(),
        )));
        let mut values = vec![0_u8; width as usize];
        let mut output = ColumnOutput::new(&mut values);
        assert_eq!(
            reader.read(
                ChunkBytes::new(&chunk, 0),
                &mut Codecs::new(),
                &mut output,
                1
            ),
            Err(ReadError::Rle {
                offset: data_page_offset,
                source: RleError::ValueOutOfRange { value: 0, max: 0 },
            })
        );
        assert_eq!(reader.dictionary.values_capacity(), 0);
    }

    #[test]
    fn a_compressed_converted_dictionary_is_allocated_only_once_it_decompresses() {
        // A compressed dictionary of 1-byte decimals whose header claims a million
        // entries, 16 MiB once converted, over four stored bytes that are no Snappy
        // block: the read fails before the entries are allocated.
        let entry_count = 1 << 20;
        let mut chunk = dict_page_header(entry_count, entry_count, 4, 0, None);
        chunk.extend_from_slice(&[0xFF; 4]);
        // The dictionary is loaded when a data page is found after it.
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 1,
            null_count: 0,
            def_levels_size: 0,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 4,
            compressed_size: 4,
            is_compressed: false,
            crc: None,
        }));
        chunk.extend_from_slice(&[12, 2, 5, 0]);
        let mut reader = reader_for_raw_chunk(chunk.len(), 1, Some(Codec::Snappy));
        reader.set_value_form(ValueForm::Converted(Conversion::DecimalFromFixed {
            stored_width: ValueWidth::new(1).unwrap(),
            output: DecimalWidth::Sixteen,
        }));
        let mut values = [0_u8; 16];
        let mut output = ColumnOutput::new(&mut values);
        let read = reader.read(
            ChunkBytes::new(&chunk, 0),
            &mut Codecs::new(),
            &mut output,
            1,
        );
        assert!(
            matches!(read, Err(ReadError::Page { offset: 0, .. })),
            "{read:?}"
        );
        assert_eq!(reader.dictionary.values_capacity(), 0);
    }

    #[test]
    fn a_converted_dictionary_is_allocated_only_once_its_bytes_are_at_hand() {
        // A dictionary of 1-byte decimals, each 16 bytes once converted: 4,096 entries
        // the header claims and the bytes passed do not hold.
        let entry_count = 4096;
        let header = dict_page_header(entry_count, entry_count, entry_count, 0, None);
        let mut chunk = header.clone();
        chunk.extend((0..entry_count).map(|index| u8::try_from(index % 128).unwrap()));
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 1,
            null_count: 0,
            def_levels_size: 0,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 4,
            compressed_size: 4,
            is_compressed: false,
            crc: None,
        }));
        // Bit width 12, then a run of one index 5 in two bytes.
        chunk.extend_from_slice(&[12, 2, 5, 0]);
        let mut reader = reader_for_raw_chunk(chunk.len(), 1, None);
        reader.set_value_form(ValueForm::Converted(Conversion::DecimalFromFixed {
            stored_width: ValueWidth::new(1).unwrap(),
            output: DecimalWidth::Sixteen,
        }));
        let mut values = [0_u8; 16];
        let mut output = ColumnOutput::new(&mut values);
        let progress = reader
            .read(
                ChunkBytes::new(&header, 0),
                &mut Codecs::new(),
                &mut output,
                1,
            )
            .unwrap();
        assert!(matches!(progress.stopped(), Stopped::MissingBytes { .. }));
        assert_eq!(reader.dictionary.values_capacity(), 0);
        // Given the bytes, the entry is read converted: 5 sign-extended.
        let read = reader
            .read(
                ChunkBytes::new(&chunk, 0),
                &mut Codecs::new(),
                &mut output,
                1,
            )
            .unwrap();
        assert_eq!(read.row_count(), 1);
        assert_eq!(i128::from_le_bytes(values), 5);
    }
}
