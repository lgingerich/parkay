//! [`ColumnReader`]: decoding one column chunk into the caller's buffers.

use super::chunk::{Chunk, CodeWidth, ValuesLayout};
use super::delta_byte_array::DeltaByteArrayState;
use super::dictionary::{DictionaryBuffer, DictionaryState};
use super::errors::ReadError;
use super::framing::{ChunkShape, PageEncoding, ParsedHeader, parse_page_header};
use super::options::ReadOptions;
use super::output::{ChunkBytes, ColumnOutput, Progress, Stopped};
use super::page::{ActivePage, CodesDecode, Decode, Target, ValuesDecode};
use super::prepare::{PrepareContext, StoredBody};
use crate::kernel::fill_bits;
use crate::limits::Limits;
use crate::page::{Codecs, PageError, page_frame};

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
/// receive narrow unsigned integer codes (`u8`, `u16`, or `u32`).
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
    values_size: usize,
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
            delta_encodings: chunk.delta_encodings(),
            nullable: chunk.nullable(),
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
    /// active, buffer-sizing errors if `output` is too small, [`ReadError::InvalidUtf8`]
    /// for invalid UTF-8 when [`ReadOptions::validate_utf8`] is enabled,
    /// [`ReadError::DecimalTooWide`] for a `BYTE_ARRAY` decimal entry too long for its
    /// integer, or page/checksum errors if the dictionary page is missing or malformed.
    pub fn read_dictionary(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_>,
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
                        return Err(ReadError::Page {
                            offset: self.position,
                            source: PageError::DictionaryMissing,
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
        let target = batch_target(output, decode, false, row_count)?;
        let mut batch = Batch {
            rows: 0,
            nulls: 0,
            values_size: 0,
            stopped: Stopped::Done,
        };
        if row_count > 0 {
            let mut context = PrepareContext {
                stored_form: shape.stored_form,
                codecs,
                scratch: &mut self.scratch,
                delta_byte_array: &mut self.delta_byte_array,
            };
            match page.read(bytes, &mut context, decode, target, &self.dictionary)? {
                Ok(step) => {
                    batch.rows = step.rows;
                    batch.values_size = step.bytes_written;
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
    /// # Errors
    ///
    /// Returns an error if [`read_dictionary`](Self::read_dictionary) has not finished in
    /// dictionary-codes mode, if `output` lacks required offsets or validity buffers or
    /// cannot hold the rows asked for (in which case nothing is read), if a `BYTE_ARRAY`
    /// value contains invalid UTF-8 when [`ReadOptions::validate_utf8`] is enabled, if a
    /// `BYTE_ARRAY` decimal is too long for its integer ([`ReadError::DecimalTooWide`]),
    /// or if a page is malformed, fails its checksum, or uses something Parkay does not
    /// read yet. After a page error the chunk cannot be read further.
    pub fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_>,
        row_count: u32,
    ) -> Result<Progress, ReadError> {
        let Some(shape) = self.chunk else {
            return Ok(empty_reader_progress(row_count));
        };
        let nullable = shape.nullable;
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
        let target = batch_target(output, decode, nullable, row_count)?;
        let batch = self.read_pages(bytes, codecs, shape, decode, target)?;
        Ok(append_batch(output, nullable, &batch))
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
        target: Target<'_>,
    ) -> Result<Batch, ReadError> {
        // The same for every step, so it is found once.
        let values_layout = decode.values_layout();
        let Target {
            mut values,
            mut offsets,
            mut validity,
            bit_offset,
            mut base_offset,
            row_count,
        } = target;
        let mut rows = 0_u32;
        let mut nulls = 0_u32;
        let mut values_size = 0_usize;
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
                codecs,
                scratch: &mut self.scratch,
                delta_byte_array: &mut self.delta_byte_array,
            };
            let step_target = Target {
                values: &mut values[..step_values_size],
                offsets: &mut offsets[..step_offsets_size],
                validity: validity.as_deref_mut(),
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
            values_size += step.bytes_written;
            // Only byte arrays read the base offset, and their bytes are capped at
            // `i32::MAX` in all. Fixed-width steps can sum past a `u32` (a few rows of a
            // very wide `FIXED_LEN_BYTE_ARRAY` do), so the sum wraps rather than overflows.
            base_offset = base_offset.wrapping_add(u32::try_from(step.bytes_written).unwrap_or(0));
            if let Some(needed) = step.output_full_needed {
                break Stopped::OutputFull { needed };
            }
            values = &mut std::mem::take(&mut values)[step.bytes_written..];
            offsets = &mut std::mem::take(&mut offsets)[step_offsets_size..];
        };
        // A bitmap's rows share bytes, so its steps report none: what it grew by follows
        // from the rows, and summed over calls is exactly the bytes that hold them.
        if values_layout == ValuesLayout::Bitmap {
            values_size = bitmap_size(bit_offset + rows as usize) - bitmap_size(bit_offset);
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
            codecs,
            scratch: &mut self.scratch,
            delta_byte_array: &mut self.delta_byte_array,
        };
        // The dictionary is read as a PLAIN page is, so converted entries are stored in
        // their output form and gathered as they are.
        let stop = self
            .dictionary
            .load(page, bytes, shape.values_decode, &mut context)?;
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
        let page_error = |source| ReadError::Page { offset, source };
        let chunk_size_left = self.chunk_end - self.position;
        if chunk_size_left == 0 {
            return Err(ReadError::ValuesMissing {
                left: self.value_count_left,
            });
        }
        let input = bytes.from(self.position);
        let Some(frame) = page_frame(input, chunk_size_left, &self.limits).map_err(page_error)?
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
                    return Err(page_error(PageError::UnexpectedDictionary));
                }
                self.dict_state = DictionaryState::Pending(ActivePage::new(value_count, page));
            }
            ParsedHeader::Data { value_count, page } => {
                let is_dictionary_encoded = matches!(page.encoding, PageEncoding::Dictionary(_));
                let needs_dictionary = self.dictionary_codes || is_dictionary_encoded;
                if needs_dictionary && matches!(self.dict_state, DictionaryState::None) {
                    return Err(page_error(PageError::DictionaryMissing));
                }
                if self.dictionary_codes && !is_dictionary_encoded {
                    return Err(page_error(PageError::DictionaryFallback));
                }
                if u64::from(value_count) > self.value_count_left {
                    return Err(page_error(PageError::ValueCount {
                        found: value_count,
                        left: self.value_count_left,
                    }));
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
fn append_batch(output: &mut ColumnOutput<'_>, nullable: bool, batch: &Batch) -> Progress {
    // A required column's validity, if the caller passed one, is filled once here, not
    // page by page.
    if !nullable && let Some(validity) = output.validity.as_deref_mut() {
        fill_bits(
            validity,
            output.row_count as usize,
            batch.rows as usize,
            true,
        );
    }
    output.row_count += batch.rows;
    output.null_count += batch.nulls;
    output.values_size += batch.values_size as u64;
    Progress {
        row_count: batch.rows,
        null_count: batch.nulls,
        stopped: batch.stopped,
    }
}

/// Checks that `output` can take `row_count` more rows of what `decode` writes, and
/// returns the part of its buffers those rows go to.
fn batch_target<'a>(
    output: &'a mut ColumnOutput<'_>,
    decode: Decode,
    nullable: bool,
    row_count: u32,
) -> Result<Target<'a>, ReadError> {
    if nullable && output.validity.is_none() {
        return Err(ReadError::ValidityMissing);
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
                    slice_byte_array_values(output.values, output.values_size);
                (values, offsets, base_offset)
            }
            (ValuesLayout::Variable, None) => return Err(ReadError::OffsetsMissing),
        };
    let total_rows = u64::from(output.row_count) + u64::from(row_count);
    if let Some(validity) = output.validity.as_deref() {
        check_validity_len(validity, total_rows)?;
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
/// width `stride` (capped at `u32::MAX` total rows so `ColumnOutput::row_count` cannot
/// overflow) and returns the mutable slice for the new batch.
fn slice_values_batch_stride(
    values: &mut [u8],
    initial_row_count: u32,
    row_count: u32,
    stride: u32,
) -> Result<&mut [u8], ReadError> {
    let total_rows = u64::from(initial_row_count) + u64::from(row_count);
    let width = u64::from(stride);
    let needed = total_rows * width;
    let found = (values.len() as u64).min(u64::from(u32::MAX) * width);
    if needed > found {
        return Err(ReadError::OutputTooSmall { needed, found });
    }
    let stride_usize = stride as usize;
    let batch_start = initial_row_count as usize * stride_usize;
    let batch_size = row_count as usize * stride_usize;
    Ok(&mut values[batch_start..batch_start + batch_size])
}

/// The bytes of a bitmap that hold `row_count` rows, a bit each.
const fn bitmap_size(row_count: usize) -> usize {
    row_count.div_ceil(8)
}

/// Validates that the bitmap `values` can hold `initial_row_count + row_count` rows, a bit
/// each (capped at `u32::MAX` total rows so `ColumnOutput::row_count` cannot overflow), and
/// returns it through the batch's last row: rows share bytes, so every step is handed the
/// whole bitmap.
fn slice_values_batch_bits(
    values: &mut [u8],
    initial_row_count: u32,
    row_count: u32,
) -> Result<&mut [u8], ReadError> {
    let total_rows = u64::from(initial_row_count) + u64::from(row_count);
    let needed = total_rows.div_ceil(8);
    let found = values.len() as u64;
    let row_count_max = found.saturating_mul(8).min(u64::from(u32::MAX));
    if total_rows > row_count_max {
        return Err(ReadError::OutputTooSmall { needed, found });
    }
    // At most `found`, a `usize`, so the conversion cannot fail.
    let size = usize::try_from(needed).unwrap_or(values.len());
    Ok(&mut values[..size])
}

/// Slices the appendable tail of `values` starting at `values_size`, capped so 32-bit
/// Arrow offsets never exceed `i32::MAX`, and returns `(append_slice, base_offset)`.
fn slice_byte_array_values(values: &mut [u8], values_size: u64) -> (&mut [u8], u32) {
    let max_append = (i32::MAX as u64).saturating_sub(values_size);
    let values_len = values.len() as u64;
    let (start, room) = if values_size < values_len {
        let start = usize::try_from(values_size).unwrap_or(values.len());
        let room = usize::try_from((values_len - values_size).min(max_append)).unwrap_or(0);
        (start, room)
    } else {
        (values.len(), 0)
    };
    let base_offset = u32::try_from(values_size).unwrap_or(i32::MAX.cast_unsigned());
    (&mut values[start..start + room], base_offset)
}

/// Validates that `offsets` can hold `(initial_row_count + row_count + 1) * 4` bytes
/// (capped at `u32::MAX` total rows), initializes the leading `0` offset when
/// `initial_row_count == 0`, and returns the mutable slice for the `row_count` ending
/// offsets of this call.
fn slice_offsets_batch(
    offsets: &mut [u8],
    initial_row_count: u32,
    row_count: u32,
) -> Result<&mut [u8], ReadError> {
    let total_rows = u64::from(initial_row_count) + u64::from(row_count);
    let needed = (total_rows + 1) * 4;
    let max_offsets_bytes = (u64::from(u32::MAX) + 1) * 4;
    let found = (offsets.len() as u64).min(max_offsets_bytes);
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
    let needed = total_rows.div_ceil(8);
    let found = validity.len() as u64;
    if needed > found {
        return Err(ReadError::ValidityTooSmall { needed, found });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
