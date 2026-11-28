//! [`ColumnReader`]: decoding one column chunk into the caller's buffers.

use super::chunk::{Chunk, CodeWidth, ValueKind, ValueWidth};
use super::dictionary::{DictionaryBuffer, DictionaryState, PendingDictionary};
use super::errors::ReadError;
use super::framing::{
    PageEncoding, PageFormat, ParsedDictionaryPage, ParsedHeader, parse_page_header,
    validate_dictionary_header_sizes, validate_page_header_sizes,
};
use super::options::ReadOptions;
use super::output::{ChunkBytes, ColumnOutput, Progress, Stopped};
use super::page::{
    ActivePage, ByteArrayTarget, PendingPage, PrepareContext, Prepared, ReadyPage, RowTarget,
};
use crate::kernel::{
    ByteArrayTruncated, decode_plain_byte_arrays, fill_bits, validate_utf8_byte_arrays,
};
use crate::limits::Limits;
use crate::page::{Codec, Codecs, Frame, PageError, page_frame};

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
/// grow its scratch or dictionary storage for a page larger than any it has seen before.
#[derive(Debug, Default)]
pub struct ColumnReader {
    /// Byte offset in the file of the next page header.
    position: u64,
    /// Byte offset in the file of the byte after the chunk's last.
    chunk_end: u64,
    /// Values of the chunk in pages not yet started.
    value_count_left: u64,
    /// Physical value layout of the current chunk, or `None` before
    /// [`begin`](Self::begin) is called.
    value_kind: Option<ValueKind>,
    /// Whether the current chunk is optional (`definition_level_max == 1`).
    nullable: bool,
    /// Whether dictionary-codes mode is active for the current chunk.
    dictionary_codes: bool,
    /// Whether at least one data page header has been consumed in this chunk.
    seen_data_page: bool,
    /// How the chunk's pages are compressed.
    codec: Codec,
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
    /// Reusable dictionary storage for materialized dictionary chunks.
    dictionary: DictionaryBuffer,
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
        self.value_kind = Some(chunk.value_kind());
        self.nullable = chunk.nullable();
        self.dictionary_codes = options.dictionary_codes() && chunk.is_dictionary_encoded();
        self.seen_data_page = false;
        self.codec = chunk.codec();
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
            DictionaryState::CodesReady { code_width, .. } => Some(code_width.bytes()),
            _ => None,
        }
    }

    /// Number of entries in the current chunk's dictionary once its header has been read,
    /// or `None` if no dictionary has been seen yet.
    #[must_use]
    pub const fn dictionary_value_count(&self) -> Option<u32> {
        self.dict_state.entry_count(self.dictionary.entry_count())
    }

    /// Decodes the chunk's dictionary page into `output` when dictionary-codes mode is
    /// active ([`is_dictionary_codes`](Self::is_dictionary_codes)).
    ///
    /// A dictionary page holds required values in the column's physical layout (fixed-width
    /// values in `output.values`, or `BYTE_ARRAY` strings in `output.values` +
    /// `output.offsets`). For fixed-width columns, if `output.values` is too small this
    /// returns [`ReadError::OutputTooSmall`] with the exact required byte length without
    /// consuming the dictionary body, so the caller can resize and call again. For
    /// `BYTE_ARRAY` columns, `output.offsets` must hold `(entries + 1) * 4` bytes and
    /// `output.values` streams cleanly via [`Stopped::OutputFull`].
    ///
    /// Once this returns [`Stopped::Done`], [`dictionary_code_size`](Self::dictionary_code_size)
    /// reports the narrowest unsigned integer code width (`1`, `2`, or `4` bytes) and
    /// [`read`](Self::read) emits codes into `output.values`.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::DictionaryCodesNotActive`] if dictionary-codes mode is not
    /// active, buffer-sizing errors if `output` is too small, [`ReadError::InvalidUtf8`]
    /// for invalid UTF-8 when [`ReadOptions::validate_utf8`] is enabled, or page/checksum
    /// errors if the dictionary page is missing or malformed.
    pub fn read_dictionary(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_>,
    ) -> Result<Progress, ReadError> {
        if !self.dictionary_codes {
            return Err(ReadError::DictionaryCodesNotActive);
        }
        let Some(value_kind) = self.value_kind else {
            return Err(ReadError::DictionaryCodesNotActive);
        };
        if matches!(self.dict_state, DictionaryState::CodesReady { .. }) {
            return Ok(Progress {
                row_count: 0,
                null_count: 0,
                stopped: Stopped::ChunkEnd,
            });
        }
        if matches!(self.dict_state, DictionaryState::None)
            && let Some(stop) = self.parse_dictionary_header(bytes, value_kind)?
        {
            return Ok(Progress {
                row_count: 0,
                null_count: 0,
                stopped: stop,
            });
        }
        match value_kind {
            ValueKind::Fixed(width) => self.read_dictionary_fixed(bytes, codecs, output, width),
            ValueKind::ByteArray => self.read_dictionary_byte_array(bytes, codecs, output),
        }
    }

    /// Parses the leading dictionary page header for [`read_dictionary`](Self::read_dictionary),
    /// transitioning `self.dict_state` to [`DictionaryState::Pending`].
    fn parse_dictionary_header(
        &mut self,
        bytes: ChunkBytes<'_>,
        value_kind: ValueKind,
    ) -> Result<Option<Stopped>, ReadError> {
        loop {
            let offset = self.position;
            let page_error = |source| ReadError::Page { offset, source };
            let chunk_size_left = self.chunk_end - self.position;
            if chunk_size_left == 0 {
                return Err(page_error(PageError::DictionaryMissing));
            }
            let input = bytes.from(self.position);
            let Some(frame) =
                page_frame(input, chunk_size_left, &self.limits).map_err(page_error)?
            else {
                let fetch_size = HEADER_FETCH_SIZE_MIN.max((input.len() as u64).saturating_mul(2));
                return Ok(Some(Stopped::MissingBytes {
                    start: self.position,
                    end: self.position + fetch_size.min(chunk_size_left),
                }));
            };
            let header = frame.header;
            let body_offset = offset + u64::from(frame.header_size);
            let next_page_offset = body_offset + u64::from(header.compressed_size);
            match parse_page_header(&header, self.nullable, self.codec, offset)? {
                ParsedHeader::Index => {
                    self.position = next_page_offset;
                }
                ParsedHeader::Data(_) => {
                    return Err(page_error(PageError::DictionaryMissing));
                }
                ParsedHeader::Dictionary(parsed) => {
                    validate_dictionary_header_sizes(&header, &parsed, value_kind)
                        .map_err(page_error)?;
                    let crc = if self.options.verify_checksums() {
                        header.crc
                    } else {
                        None
                    };
                    self.position = next_page_offset;
                    self.dict_state = DictionaryState::Pending(PendingDictionary {
                        offset,
                        body_offset,
                        stored_size: header.compressed_size,
                        uncompressed_size: header.uncompressed_size,
                        value_count: parsed.value_count,
                        crc,
                        compressed: parsed.compressed,
                    });
                    return Ok(None);
                }
            }
        }
    }

    /// Decodes a fixed-width dictionary page directly into `output` in one shot.
    fn read_dictionary_fixed(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_>,
        width: ValueWidth,
    ) -> Result<Progress, ReadError> {
        let DictionaryState::Pending(pending) = self.dict_state else {
            unreachable!("fixed-width dictionary only enters Pending before CodesReady");
        };
        let count = pending.value_count;
        let out = slice_values_batch_stride(output.values, output.row_count, count, width.bytes())?;
        let total_rows = u64::from(output.row_count) + u64::from(count);
        if let Some(validity) = output.validity.as_deref() {
            check_validity_len(validity, total_rows)?;
        }
        let Some(body) = pending.fetch_and_verify(bytes)? else {
            return Ok(Progress {
                row_count: 0,
                null_count: 0,
                stopped: pending.missing_bytes(),
            });
        };
        if pending.compressed {
            if !out.is_empty() || !body.is_empty() {
                codecs
                    .decompress(self.codec, body, out)
                    .map_err(|source| ReadError::Page {
                        offset: pending.offset,
                        source,
                    })?;
            }
        } else {
            out.copy_from_slice(body);
        }
        if let Some(validity) = output.validity.as_deref_mut() {
            fill_bits(validity, output.row_count as usize, count as usize, true);
        }
        output.row_count += count;
        output.values_size += u64::from(count) * u64::from(width.bytes());
        self.dict_state = DictionaryState::CodesReady {
            entry_count: count,
            code_width: CodeWidth::for_dict_len(count),
        };
        Ok(Progress {
            row_count: count,
            null_count: 0,
            stopped: Stopped::Done,
        })
    }

    /// Verifies and (if compressed) decompresses a `BYTE_ARRAY` dictionary body once into
    /// `self.scratch`, updating `self.dict_state` so `OutputFull` retries skip repeating
    /// CRC or decompression.
    fn prepare_dictionary_byte_array(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        pending: PendingDictionary,
        prepared: bool,
        rows_read: u32,
        values_cursor: u32,
    ) -> Result<Option<Stopped>, ReadError> {
        if prepared {
            if !pending.compressed
                && bytes
                    .from(pending.body_offset)
                    .get(..pending.stored_size as usize)
                    .is_none()
            {
                return Ok(Some(pending.missing_bytes()));
            }
            return Ok(None);
        }
        let Some(body) = pending.fetch_and_verify(bytes)? else {
            return Ok(Some(pending.missing_bytes()));
        };
        if pending.compressed {
            let size = pending.uncompressed_size as usize;
            if self.scratch.len() < size {
                self.scratch.resize(size, 0);
            }
            if size > 0 || !body.is_empty() {
                codecs
                    .decompress(self.codec, body, &mut self.scratch[..size])
                    .map_err(|source| ReadError::Page {
                        offset: pending.offset,
                        source,
                    })?;
            }
        }
        self.dict_state = DictionaryState::Reading {
            pending,
            prepared: true,
            rows_read,
            values_cursor,
        };
        Ok(None)
    }

    /// Streams a `BYTE_ARRAY` dictionary page into `output`, supporting `OutputFull`
    /// resumption without re-verifying CRC or re-decompressing.
    fn read_dictionary_byte_array(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_>,
    ) -> Result<Progress, ReadError> {
        let (pending, prepared, rows_read, values_cursor) = match self.dict_state {
            DictionaryState::Pending(pending) => (pending, false, 0, 0),
            DictionaryState::Reading {
                pending,
                prepared,
                rows_read,
                values_cursor,
            } => (pending, prepared, rows_read, values_cursor),
            _ => unreachable!("handled in read_dictionary"),
        };
        let rows_remaining = pending.value_count - rows_read;
        let Some(offsets) = output.offsets.as_deref_mut() else {
            return Err(ReadError::OffsetsMissing);
        };
        let out_offsets = slice_offsets_batch(offsets, output.row_count, rows_remaining)?;
        let total_rows = u64::from(output.row_count) + u64::from(rows_remaining);
        if let Some(validity) = output.validity.as_deref() {
            check_validity_len(validity, total_rows)?;
        }
        if let Some(stop) = self.prepare_dictionary_byte_array(
            bytes,
            codecs,
            pending,
            prepared,
            rows_read,
            values_cursor,
        )? {
            return Ok(Progress {
                row_count: 0,
                null_count: 0,
                stopped: stop,
            });
        }
        let dict_buf = if pending.compressed {
            &self.scratch[..pending.uncompressed_size as usize]
        } else {
            &bytes.from(pending.body_offset)[..pending.stored_size as usize]
        };
        let (out_values, base_offset) = slice_byte_array_values(output.values, output.values_size);
        let batch = decode_plain_byte_arrays(
            &dict_buf[values_cursor as usize..],
            out_values,
            out_offsets,
            base_offset,
            rows_remaining,
        )
        .map_err(|ByteArrayTruncated| {
            dict_values_size_error(pending, u64::from(pending.uncompressed_size) + 1)
        })?;
        let consumed =
            u32::try_from(batch.src_consumed).unwrap_or(pending.uncompressed_size - values_cursor);
        let new_cursor = values_cursor + consumed;
        let new_rows_read = rows_read + batch.rows;
        if new_rows_read == pending.value_count && new_cursor != pending.uncompressed_size {
            return Err(dict_values_size_error(pending, u64::from(new_cursor)));
        }
        if self.options.validate_utf8()
            && !validate_utf8_byte_arrays(
                &out_values[..batch.dst_written],
                &out_offsets[..batch.rows as usize * 4],
                base_offset,
            )
        {
            return Err(ReadError::InvalidUtf8 {
                offset: pending.offset,
            });
        }
        if let Some(validity) = output.validity.as_deref_mut() {
            fill_bits(
                validity,
                output.row_count as usize,
                batch.rows as usize,
                true,
            );
        }
        output.row_count += batch.rows;
        output.values_size += batch.dst_written as u64;
        let stopped = finish_dict_byte_array_step(
            &mut self.dict_state,
            pending,
            new_rows_read,
            new_cursor,
            batch.next_value_size,
        );
        Ok(Progress {
            row_count: batch.rows,
            null_count: 0,
            stopped,
        })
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
    /// value contains invalid UTF-8 when [`ReadOptions::validate_utf8`] is enabled, or if
    /// a page is malformed, fails its checksum, or uses something Parkay does not read
    /// yet. After a page error the chunk cannot be read further.
    pub fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_>,
        row_count: u32,
    ) -> Result<Progress, ReadError> {
        let Some(value_kind) = self.value_kind else {
            return Ok(empty_reader_progress(row_count));
        };
        let (rows, nulls, bytes_written, stopped) = if self.dictionary_codes {
            self.read_codes_batch(bytes, codecs, output, value_kind, row_count)?
        } else {
            match value_kind {
                ValueKind::Fixed(value_width) => {
                    self.read_fixed_batch(bytes, codecs, output, value_width, row_count)?
                }
                ValueKind::ByteArray => {
                    self.read_byte_array_batch(bytes, codecs, output, row_count)?
                }
            }
        };
        if !self.nullable
            && let Some(validity) = output.validity.as_deref_mut()
        {
            fill_bits(validity, output.row_count as usize, rows as usize, true);
        }
        output.row_count += rows;
        output.null_count += nulls;
        output.values_size += bytes_written;
        Ok(Progress {
            row_count: rows,
            null_count: nulls,
            stopped,
        })
    }

    /// Validates `output` for a dictionary-codes batch and reads narrow codes.
    fn read_codes_batch(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_>,
        value_kind: ValueKind,
        row_count: u32,
    ) -> Result<(u32, u32, u64, Stopped), ReadError> {
        let DictionaryState::CodesReady {
            entry_count,
            code_width,
        } = self.dict_state
        else {
            return Err(ReadError::DictionaryNotRead);
        };
        let target = prepare_row_target(output, self.nullable, row_count, code_width.bytes())?;
        let (rows, nulls, stopped) =
            self.read_code_pages(bytes, codecs, value_kind, entry_count, code_width, target)?;
        Ok((
            rows,
            nulls,
            u64::from(rows) * u64::from(code_width.bytes()),
            stopped,
        ))
    }

    /// Validates `output` for a fixed-width batch and reads materialized values.
    fn read_fixed_batch(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_>,
        value_width: ValueWidth,
        row_count: u32,
    ) -> Result<(u32, u32, u64, Stopped), ReadError> {
        let target = prepare_row_target(output, self.nullable, row_count, value_width.bytes())?;
        let (rows, nulls, stopped) = self.read_fixed_pages(bytes, codecs, value_width, target)?;
        Ok((
            rows,
            nulls,
            u64::from(rows) * u64::from(value_width.bytes()),
            stopped,
        ))
    }

    /// Validates `output` for a `BYTE_ARRAY` batch and reads materialized strings.
    fn read_byte_array_batch(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_>,
        row_count: u32,
    ) -> Result<(u32, u32, u64, Stopped), ReadError> {
        let Some(offsets) = output.offsets.as_deref_mut() else {
            return Err(ReadError::OffsetsMissing);
        };
        let validity = output.validity.as_deref_mut();
        if validity.is_none() && self.nullable {
            return Err(ReadError::ValidityMissing);
        }
        let out_offsets = slice_offsets_batch(offsets, output.row_count, row_count)?;
        let total_rows = u64::from(output.row_count) + u64::from(row_count);
        if let Some(validity) = validity.as_deref() {
            check_validity_len(validity, total_rows)?;
        }
        let (out_values, base_offset) = slice_byte_array_values(output.values, output.values_size);
        let target = ByteArrayTarget {
            values: out_values,
            offsets: out_offsets,
            validity: if self.nullable { validity } else { None },
            bit_offset: output.row_count as usize,
            base_offset,
            row_count,
            validate_utf8: self.options.validate_utf8(),
        };
        let (rows, nulls, written, stopped) = self.read_byte_array_pages(bytes, codecs, target)?;
        Ok((rows, nulls, written as u64, stopped))
    }

    /// Loads a deferred [`DictionaryState::Pending`] dictionary (from an earlier `skip`)
    /// into `self.dictionary` before decoding a dictionary-encoded data page.
    ///
    /// Restores `self.scratch` if the active page had already been decompressed into it
    /// during a partial skip and loading a compressed `BYTE_ARRAY` dictionary reused
    /// `self.scratch`.
    #[inline(never)]
    fn ensure_materialized_dictionary(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        value_kind: ValueKind,
    ) -> Result<Option<Stopped>, ReadError> {
        let DictionaryState::Pending(pending) = self.dict_state else {
            return Ok(None);
        };
        let needs_scratch_restore = pending.compressed
            && value_kind == ValueKind::ByteArray
            && self
                .page
                .is_some_and(|p| p.ready.is_some_and(|r| r.uses_scratch()));
        if needs_scratch_restore && let Some(page) = self.page {
            // Verify the active page's compressed bytes are still available before
            // overwriting `self.scratch` with the dictionary decompression.
            if bytes
                .from(page.pending.body_offset)
                .get(..page.pending.stored_size as usize)
                .is_none()
            {
                return Ok(Some(page.pending.missing_bytes()));
            }
        }
        let mut context = PrepareContext {
            value_kind,
            codec: self.codec,
            codecs,
            scratch: &mut self.scratch,
        };
        if let Some(stop) = pending.load_into_buffer(
            bytes,
            self.options.validate_utf8(),
            &mut context,
            &mut self.dictionary,
        )? {
            return Ok(Some(stop));
        }
        self.dict_state = DictionaryState::Loaded;
        if needs_scratch_restore && let Some(page) = self.page {
            page.restore_scratch(bytes, self.codec, codecs, &mut self.scratch)?;
        }
        Ok(None)
    }

    /// Unified page-reading loop for required (`target.validity == None`) and nullable
    /// (`target.validity == Some`) fixed-width columns (PLAIN and materialized
    /// dictionary).
    fn read_fixed_pages(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        value_width: ValueWidth,
        target: RowTarget<'_>,
    ) -> Result<(u32, u32, Stopped), ReadError> {
        let RowTarget {
            values: mut out,
            mut validity,
            bit_offset,
            row_count,
        } = target;
        let value_kind = ValueKind::Fixed(value_width);
        let mut rows = 0_u32;
        let mut nulls = 0_u32;
        // Bounded: every pass reads at least one row, starts a page (after which the next
        // pass reads from it), or leaves the loop.
        let stopped = loop {
            if rows == row_count {
                break Stopped::Done;
            }
            if self
                .page
                .is_some_and(|p| p.pending.encoding == PageEncoding::Dictionary)
                && matches!(self.dict_state, DictionaryState::Pending(_))
                && let Some(stop) =
                    self.ensure_materialized_dictionary(bytes, codecs, value_kind)?
            {
                break stop;
            }
            // The page is used in place: copying it out of `self.page` and back each
            // batch cost about 1% of `int32` reads.
            let Some(page) = &mut self.page else {
                if let Some(stop) = self.next_page(bytes, codecs, value_kind, false)? {
                    break stop;
                }
                continue;
            };
            let wanted = (row_count - rows).min(page.value_count_left);
            let dst_bit_offset = bit_offset + rows as usize;
            let is_page_end = wanted == page.value_count_left;
            let row_bytes = wanted as usize * value_width.bytes_usize();
            let ready = if let Some(ready) = &mut page.ready {
                ready
            } else {
                let direct = (wanted == page.value_count
                    && page.pending.encoding == PageEncoding::Plain)
                    .then(|| RowTarget {
                        values: &mut out[..row_bytes],
                        validity: validity.as_deref_mut(),
                        bit_offset: dst_bit_offset,
                        row_count: page.value_count,
                    });
                let mut context = PrepareContext {
                    value_kind,
                    codec: self.codec,
                    codecs,
                    scratch: &mut self.scratch,
                };
                match page.pending.prepare_for_read(
                    bytes,
                    page.offset,
                    page.value_count,
                    page.value_count_left,
                    &mut context,
                    direct,
                )? {
                    Prepared::Ready(ready) => page.ready.insert(ready),
                    Prepared::Written => {
                        out = &mut out[row_bytes..];
                        rows += page.value_count;
                        self.page = None;
                        continue;
                    }
                    Prepared::Missing(stop) => break stop,
                }
            };
            let buf = match ready.buffer(bytes, &self.scratch) {
                Ok(buf) => buf,
                Err(stop) => break stop,
            };
            let (dest, rest) = out.split_at_mut(row_bytes);
            let page_target = RowTarget {
                values: dest,
                validity: validity.as_deref_mut(),
                bit_offset: dst_bit_offset,
                row_count: wanted,
            };
            let valid = ready
                .decode_fixed_rows(
                    buf,
                    page_target,
                    value_width,
                    &self.dictionary,
                    page.value_count,
                    is_page_end,
                )
                .map_err(|err| err.into_read_error(page.offset))?;
            out = rest;
            rows += wanted;
            nulls += wanted - valid;
            if is_page_end {
                self.page = None;
            } else {
                page.value_count_left -= wanted;
            }
        };
        Ok((rows, nulls, stopped))
    }

    /// Page-reading loop for dictionary-codes mode (`u8`, `u16`, or `u32` codes).
    fn read_code_pages(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        value_kind: ValueKind,
        dict_len: u32,
        code_width: CodeWidth,
        target: RowTarget<'_>,
    ) -> Result<(u32, u32, Stopped), ReadError> {
        let RowTarget {
            values: mut out,
            mut validity,
            bit_offset,
            row_count,
        } = target;
        let mut rows = 0_u32;
        let mut nulls = 0_u32;
        let stopped = loop {
            if rows == row_count {
                break Stopped::Done;
            }
            let Some(page) = &mut self.page else {
                if let Some(stop) = self.next_page(bytes, codecs, value_kind, false)? {
                    break stop;
                }
                continue;
            };
            let page_offset = page.offset;
            let wanted = (row_count - rows).min(page.value_count_left);
            let dst_bit_offset = bit_offset + rows as usize;
            let is_page_end = wanted == page.value_count_left;
            let row_bytes = wanted as usize * code_width.bytes_usize();
            let mut context = PrepareContext {
                value_kind,
                codec: self.codec,
                codecs,
                scratch: &mut self.scratch,
            };
            let ready = match page.ensure_ready(bytes, &mut context)? {
                Ok(ready) => ready,
                Err(stop) => break stop,
            };
            let buf = match ready.buffer(bytes, &self.scratch) {
                Ok(buf) => buf,
                Err(stop) => break stop,
            };
            let (dest, rest) = out.split_at_mut(row_bytes);
            let page_target = RowTarget {
                values: dest,
                validity: validity.as_deref_mut(),
                bit_offset: dst_bit_offset,
                row_count: wanted,
            };
            let valid = ready
                .decode_code_rows(buf, page_target, dict_len, code_width)
                .map_err(|err| err.into_read_error(page_offset))?;
            out = rest;
            rows += wanted;
            nulls += wanted - valid;
            if is_page_end {
                self.page = None;
            } else {
                page.value_count_left -= wanted;
            }
        };
        Ok((rows, nulls, stopped))
    }

    /// Page-reading loop for required and nullable `BYTE_ARRAY` columns (PLAIN and
    /// materialized dictionary).
    fn read_byte_array_pages(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        mut target: ByteArrayTarget<'_>,
    ) -> Result<(u32, u32, usize, Stopped), ReadError> {
        let mut rows = 0_u32;
        let mut nulls = 0_u32;
        let mut bytes_written = 0_usize;

        let stopped = loop {
            if rows == target.row_count {
                break Stopped::Done;
            }
            if self
                .page
                .is_some_and(|p| p.pending.encoding == PageEncoding::Dictionary)
                && matches!(self.dict_state, DictionaryState::Pending(_))
                && let Some(stop) =
                    self.ensure_materialized_dictionary(bytes, codecs, ValueKind::ByteArray)?
            {
                break stop;
            }
            let Some(page) = &mut self.page else {
                if let Some(stop) = self.next_page(bytes, codecs, ValueKind::ByteArray, false)? {
                    break stop;
                }
                continue;
            };
            let page_offset = page.offset;
            let page_value_count = page.value_count;
            let page_value_count_left = page.value_count_left;
            let wanted = (target.row_count - rows).min(page_value_count_left);
            let dst_bit_offset = target.bit_offset + rows as usize;
            let is_page_end = wanted == page_value_count_left;
            let mut context = PrepareContext {
                value_kind: ValueKind::ByteArray,
                codec: self.codec,
                codecs,
                scratch: &mut self.scratch,
            };
            let ready = match page.ensure_ready(bytes, &mut context)? {
                Ok(ready) => ready,
                Err(stop) => break stop,
            };
            let buf = match ready.buffer(bytes, &self.scratch) {
                Ok(buf) => buf,
                Err(stop) => break stop,
            };
            let (dest_offsets, rest_offsets) = target.offsets.split_at_mut(wanted as usize * 4);
            let page_target = ByteArrayTarget {
                values: &mut *target.values,
                offsets: dest_offsets,
                validity: target.validity.as_deref_mut(),
                bit_offset: dst_bit_offset,
                base_offset: target.base_offset,
                row_count: wanted,
                validate_utf8: target.validate_utf8,
            };
            let step = ready
                .decode_byte_array_rows(
                    buf,
                    page_target,
                    &self.dictionary,
                    page_value_count,
                    page_value_count_left,
                    is_page_end,
                )
                .map_err(|err| err.into_read_error(page_offset))?;
            rows += step.rows;
            nulls += step.rows - step.valid;
            bytes_written += step.bytes_written;
            target.base_offset += u32::try_from(step.bytes_written).unwrap_or(0);
            if let Some(needed) = step.output_full_needed {
                page.value_count_left -= step.rows;
                break Stopped::OutputFull { needed };
            }
            target.values = &mut target.values[step.bytes_written..];
            target.offsets = rest_offsets;
            if is_page_end {
                self.page = None;
            } else {
                page.value_count_left -= step.rows;
            }
        };
        Ok((rows, nulls, bytes_written, stopped))
    }

    /// Passes over up to `row_count` rows without decoding them.
    ///
    /// A page that is skipped whole (or skipped to its end) is neither checksummed nor
    /// decompressed, so `bytes` need only hold its header; a dictionary page passed over
    /// during `skip` is likewise deferred without touching its body until a later `read`
    /// needs it. Skipping *partway* into a nullable, `BYTE_ARRAY`, or dictionary data page
    /// prepares that page and advances its decoders so the next `read` lands at the right
    /// row.
    ///
    /// # Errors
    ///
    /// Returns an error if a page is malformed, fails its checksum on a partial skip, or
    /// uses something Parkay does not read yet. After a page error the chunk cannot be
    /// read further.
    pub fn skip(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        row_count: u32,
    ) -> Result<Progress, ReadError> {
        let Some(value_kind) = self.value_kind else {
            return Ok(empty_reader_progress(row_count));
        };
        let mut rows = 0_u32;
        // Bounded as in `read`.
        let stopped = loop {
            if rows == row_count {
                break Stopped::Done;
            }
            let Some(page) = &mut self.page else {
                if let Some(stop) = self.next_page(bytes, codecs, value_kind, true)? {
                    break stop;
                }
                continue;
            };
            let count = (row_count - rows).min(page.value_count_left);
            if count == page.value_count_left {
                self.page = None;
                rows += count;
                continue;
            }
            if page.ready.is_none()
                && page.pending.encoding == PageEncoding::Plain
                && matches!(value_kind, ValueKind::Fixed(_))
                && page.pending.format == PageFormat::Required
            {
                page.value_count_left -= count;
                rows += count;
                continue;
            }
            let page_offset = page.offset;
            let page_value_count = page.value_count;
            let mut context = PrepareContext {
                value_kind,
                codec: self.codec,
                codecs,
                scratch: &mut self.scratch,
            };
            let ready = match page.ensure_ready(bytes, &mut context)? {
                Ok(ready) => ready,
                Err(stop) => break stop,
            };
            if let Some(stop) = ready
                .skip_rows(bytes, &self.scratch, count, value_kind, page_value_count)
                .map_err(|err| err.into_read_error(page_offset))?
            {
                break stop;
            }
            page.value_count_left -= count;
            rows += count;
        };
        Ok(Progress {
            row_count: rows,
            null_count: 0,
            stopped,
        })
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
        codecs: &mut Codecs,
        value_kind: ValueKind,
        allow_defer_dict: bool,
    ) -> Result<Option<Stopped>, ReadError> {
        while self.page.is_none() {
            if !allow_defer_dict
                && !self.dictionary_codes
                && matches!(self.dict_state, DictionaryState::Pending(_))
                && let Some(stop) =
                    self.ensure_materialized_dictionary(bytes, codecs, value_kind)?
            {
                return Ok(Some(stop));
            }
            if self.value_count_left == 0 {
                return Ok(Some(Stopped::ChunkEnd));
            }
            if let Some(stop) = self.page_begin(bytes, codecs, value_kind, allow_defer_dict)? {
                return Ok(Some(stop));
            }
        }
        Ok(None)
    }

    /// Validates and records (and eagerly loads unless `allow_defer_dict`) a dictionary
    /// page encountered during [`page_begin`](Self::page_begin).
    fn begin_dictionary_page(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        frame: &Frame,
        dict_parsed: &ParsedDictionaryPage,
        value_kind: ValueKind,
        allow_defer_dict: bool,
    ) -> Result<Option<Stopped>, ReadError> {
        let offset = self.position;
        let header = &frame.header;
        let body_offset = offset + u64::from(frame.header_size);
        let page_error = |source| ReadError::Page { offset, source };
        if !matches!(self.dict_state, DictionaryState::None) || self.seen_data_page {
            return Err(page_error(PageError::UnexpectedDictionary));
        }
        validate_dictionary_header_sizes(header, dict_parsed, value_kind).map_err(page_error)?;
        let crc = if self.options.verify_checksums() {
            header.crc
        } else {
            None
        };
        let pending = PendingDictionary {
            offset,
            body_offset,
            stored_size: header.compressed_size,
            uncompressed_size: header.uncompressed_size,
            value_count: dict_parsed.value_count,
            crc,
            compressed: dict_parsed.compressed,
        };
        self.dict_state = DictionaryState::Pending(pending);
        self.position = body_offset + u64::from(header.compressed_size);
        if allow_defer_dict {
            return Ok(None);
        }
        let mut context = PrepareContext {
            value_kind,
            codec: self.codec,
            codecs,
            scratch: &mut self.scratch,
        };
        if let Some(stop) = pending.load_into_buffer(
            bytes,
            self.options.validate_utf8(),
            &mut context,
            &mut self.dictionary,
        )? {
            return Ok(Some(stop));
        }
        self.dict_state = DictionaryState::Loaded;
        Ok(None)
    }

    /// Decodes the header at `self.position` and starts its page in `self.page`, or
    /// handles a dictionary/index/empty page.
    ///
    /// Leaves `self.position` unchanged when header bytes are missing.
    fn page_begin(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        value_kind: ValueKind,
        allow_defer_dict: bool,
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
        let body_offset = offset + u64::from(frame.header_size);
        let next_page_offset = body_offset + u64::from(header.compressed_size);
        debug_assert!(next_page_offset <= self.chunk_end);

        let parsed = match parse_page_header(&header, self.nullable, self.codec, offset)? {
            ParsedHeader::Index => {
                self.position = next_page_offset;
                return Ok(None);
            }
            ParsedHeader::Dictionary(dict_parsed) => {
                return self.begin_dictionary_page(
                    bytes,
                    codecs,
                    &frame,
                    &dict_parsed,
                    value_kind,
                    allow_defer_dict,
                );
            }
            ParsedHeader::Data(parsed) => parsed,
        };

        if self.dictionary_codes && parsed.encoding == PageEncoding::Plain {
            return Err(page_error(PageError::DictionaryFallback));
        }
        if parsed.encoding == PageEncoding::Dictionary
            && matches!(self.dict_state, DictionaryState::None)
        {
            return Err(page_error(PageError::DictionaryMissing));
        }
        validate_page_header_sizes(&header, &parsed, value_kind, self.value_count_left)
            .map_err(page_error)?;

        self.seen_data_page = true;
        self.position = next_page_offset;
        self.value_count_left -= u64::from(parsed.value_count);

        if parsed.value_count == 0 {
            return Ok(None);
        }

        let crc = if self.options.verify_checksums() {
            header.crc
        } else {
            None
        };
        // A PLAIN required page with nothing to verify or decompress starts ready, saving
        // the pending-to-ready transition on every page of the plainest chunks (measured:
        // `int32_small_pages`).
        let ready = (parsed.encoding == PageEncoding::Plain
            && crc.is_none()
            && !parsed.compressed
            && parsed.format == PageFormat::Required)
            .then(|| ReadyPage::stored_required(body_offset, header.compressed_size));
        self.page = Some(ActivePage {
            offset,
            value_count: parsed.value_count,
            value_count_left: parsed.value_count,
            pending: PendingPage {
                body_offset,
                stored_size: header.compressed_size,
                uncompressed_size: header.uncompressed_size,
                crc,
                compressed: parsed.compressed,
                encoding: parsed.encoding,
                format: parsed.format,
            },
            ready,
        });
        Ok(None)
    }
}

/// Validates `output` buffers for a fixed-stride (`1`, `2`, `4`, or `8` bytes/row) batch
/// and returns its [`RowTarget`].
fn prepare_row_target<'a>(
    output: &'a mut ColumnOutput<'_>,
    nullable: bool,
    row_count: u32,
    stride: u32,
) -> Result<RowTarget<'a>, ReadError> {
    if output.validity.is_none() && nullable {
        return Err(ReadError::ValidityMissing);
    }
    let values = slice_values_batch_stride(output.values, output.row_count, row_count, stride)?;
    let total_rows = u64::from(output.row_count) + u64::from(row_count);
    if let Some(validity) = output.validity.as_deref() {
        check_validity_len(validity, total_rows)?;
    }
    Ok(RowTarget {
        values,
        validity: if nullable {
            output.validity.as_deref_mut()
        } else {
            None
        },
        bit_offset: output.row_count as usize,
        row_count,
    })
}

/// Builds a [`PageError::ValuesSize`] error attributed to `pending`'s header offset.
const fn dict_values_size_error(pending: PendingDictionary, expected: u64) -> ReadError {
    ReadError::Page {
        offset: pending.offset,
        source: PageError::ValuesSize {
            values: pending.value_count,
            expected,
            found: pending.uncompressed_size,
        },
    }
}

/// Updates `dict_state` after a `BYTE_ARRAY` dictionary decode step and returns its
/// stopping reason.
fn finish_dict_byte_array_step(
    dict_state: &mut DictionaryState,
    pending: PendingDictionary,
    new_rows_read: u32,
    new_cursor: u32,
    next_value_size: Option<u32>,
) -> Stopped {
    if let Some(next_len) = next_value_size {
        *dict_state = DictionaryState::Reading {
            pending,
            prepared: true,
            rows_read: new_rows_read,
            values_cursor: new_cursor,
        };
        let needed = (pending.uncompressed_size - new_cursor)
            .saturating_sub((pending.value_count - new_rows_read).saturating_mul(4))
            .max(next_len);
        Stopped::OutputFull { needed }
    } else {
        *dict_state = DictionaryState::CodesReady {
            entry_count: pending.value_count,
            code_width: CodeWidth::for_dict_len(pending.value_count),
        };
        Stopped::Done
    }
}

/// Progress returned by `read` or `skip` before [`ColumnReader::begin`] has been called.
const fn empty_reader_progress(row_count: u32) -> Progress {
    Progress {
        row_count: 0,
        null_count: 0,
        stopped: if row_count == 0 {
            Stopped::Done
        } else {
            Stopped::ChunkEnd
        },
    }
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
mod tests {
    use super::*;
    use crate::kernel::RleError;
    use crate::thrift::test_support::{Value, encoded};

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

    fn reader_for_raw_chunk(chunk_len: usize, value_count: u64, codec: Codec) -> ColumnReader {
        ColumnReader {
            position: 0,
            chunk_end: chunk_len as u64,
            value_count_left: value_count,
            value_kind: Some(ValueKind::Fixed(ValueWidth::Four)),
            nullable: false,
            dictionary_codes: false,
            seen_data_page: false,
            codec,
            options: ReadOptions::new(),
            limits: Limits::new(),
            dict_state: DictionaryState::None,
            page: None,
            scratch: Vec::new(),
            dictionary: DictionaryBuffer::default(),
        }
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

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, Codec::Snappy);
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
        assert_eq!(reader.scratch, []);
    }

    #[test]
    fn v2_uncompressed_page_with_mismatched_sizes_in_snappy_chunk_is_rejected() {
        let mut chunk = v2_page_header(4, 16, 12, false, None);
        chunk.extend_from_slice(&[0_u8; 12]);

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, Codec::Snappy);
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut output = ColumnOutput::new(&mut batch);
        assert_eq!(
            reader.read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4),
            Err(ReadError::Page {
                offset: 0,
                source: PageError::SizesDiffer {
                    compressed: 12,
                    uncompressed: 16,
                },
            })
        );
    }

    #[test]
    fn empty_compressed_page_is_skipped_without_decompressing() {
        let mut chunk = v2_page_header(0, 0, 1, true, None);
        chunk.push(0xFF);
        chunk.extend_from_slice(&v2_page_header(2, 8, 8, false, None));
        let expected: Vec<u8> = [7_i32, 9]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        chunk.extend_from_slice(&expected);

        let mut reader = reader_for_raw_chunk(chunk.len(), 2, Codec::Snappy);
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 8];
        let mut output = ColumnOutput::new(&mut batch);
        let progress = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 2)
            .unwrap();
        assert_eq!(
            (progress.row_count(), progress.stopped()),
            (2, Stopped::Done)
        );
        assert_eq!(batch, expected.as_slice());
    }

    #[test]
    fn row_count_overflowing_u32_is_rejected_without_panicking() {
        let mut reader = reader_for_raw_chunk(0, 0, Codec::Uncompressed);
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut output = ColumnOutput {
            values: &mut batch,
            offsets: None,
            validity: None,
            row_count: u32::MAX - 1,
            null_count: 0,
            values_size: 0,
        };
        assert_eq!(
            reader.read(ChunkBytes::new(&[], 0), &mut codecs, &mut output, 2),
            Err(ReadError::OutputTooSmall {
                needed: (u64::from(u32::MAX) + 1) * 4,
                found: 16,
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

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, Codec::Snappy);
        reader.nullable = true;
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
    fn v2_all_null_compressed_page_with_empty_values_section_succeeds() {
        let def_levels = [8_u8, 0];
        let mut chunk = v2_nullable_page_header(4, 4, 2, 2, 2, true, None);
        chunk.extend_from_slice(&def_levels);

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, Codec::Zstd);
        reader.nullable = true;
        let mut codecs = Codecs::new();
        let mut batch = [0xAA_u8; 16];
        let mut validity = [0xFF_u8; 1];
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
            (4, 4, Stopped::Done)
        );
        assert_eq!(validity, [0]);
    }

    #[test]
    fn malformed_rle_definition_levels_return_read_error_rle() {
        let make_v2_chunk = |def_levels: &[u8], values_len: usize| {
            let def_len = i32::try_from(def_levels.len()).unwrap();
            let total_len = i32::try_from(def_levels.len() + values_len).unwrap();
            let mut chunk =
                v2_nullable_page_header(4, 0, def_len, total_len, total_len, false, None);
            chunk.extend_from_slice(def_levels);
            chunk.extend(std::iter::repeat_n(0_u8, values_len));
            chunk
        };
        let read_v2 = |chunk: &[u8]| {
            let mut reader = reader_for_raw_chunk(chunk.len(), 4, Codec::Uncompressed);
            reader.nullable = true;
            let mut codecs = Codecs::new();
            let mut batch = [0_u8; 16];
            let mut validity = [0_u8; 1];
            let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
            reader.read(ChunkBytes::new(chunk, 0), &mut codecs, &mut output, 4)
        };

        let out_of_range = make_v2_chunk(&[8, 2], 16);
        assert_eq!(
            read_v2(&out_of_range),
            Err(ReadError::Rle {
                offset: 0,
                source: RleError::ValueOutOfRange { value: 2, max: 1 },
            })
        );

        let truncated = make_v2_chunk(&[0x80], 16);
        assert_eq!(
            read_v2(&truncated),
            Err(ReadError::Rle {
                offset: 0,
                source: RleError::UnexpectedEof,
            })
        );

        let mixed_truncated = make_v2_chunk(&[4, 1, 0x80], 8);
        assert_eq!(
            read_v2(&mixed_truncated),
            Err(ReadError::Rle {
                offset: 0,
                source: RleError::UnexpectedEof,
            })
        );

        let mut skip_reader = reader_for_raw_chunk(mixed_truncated.len(), 4, Codec::Uncompressed);
        skip_reader.nullable = true;
        let mut codecs = Codecs::new();
        assert_eq!(
            skip_reader.skip(ChunkBytes::new(&mixed_truncated, 0), &mut codecs, 3),
            Err(ReadError::Rle {
                offset: 0,
                source: RleError::UnexpectedEof,
            })
        );
    }

    #[test]
    fn compressed_page_verifies_crc_before_decompressing_or_writing() {
        let plain: Vec<u8> = [1_i32, 2, 3, 4]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let compressed = snap::raw::Encoder::new().compress_vec(&plain).unwrap();
        let good_crc = crc32fast::hash(&compressed);
        let bad_crc = good_crc ^ 1;
        let compressed_len = i32::try_from(compressed.len()).unwrap();

        let mut good_chunk = v2_page_header(4, 16, compressed_len, true, Some(good_crc));
        good_chunk.extend_from_slice(&compressed);
        for batch_rows in [4_u32, 2] {
            let mut reader = reader_for_raw_chunk(good_chunk.len(), 4, Codec::Snappy);
            let mut codecs = Codecs::new();
            let mut decoded = Vec::new();
            loop {
                let mut batch = vec![0_u8; batch_rows as usize * 4];
                let mut output = ColumnOutput::new(&mut batch);
                let progress = reader
                    .read(
                        ChunkBytes::new(&good_chunk, 0),
                        &mut codecs,
                        &mut output,
                        batch_rows,
                    )
                    .unwrap();
                decoded.extend_from_slice(&batch[..progress.row_count() as usize * 4]);
                if progress.stopped() == Stopped::ChunkEnd {
                    break;
                }
            }
            assert_eq!(decoded, plain);
        }

        let corrupt_body = vec![0xFF_u8; compressed.len()];
        let corrupt_found = crc32fast::hash(&corrupt_body);
        let mut bad_chunk = v2_page_header(4, 16, compressed_len, true, Some(bad_crc));
        bad_chunk.extend_from_slice(&corrupt_body);
        let mut reader = reader_for_raw_chunk(bad_chunk.len(), 4, Codec::Snappy);
        let mut codecs = Codecs::new();
        let mut batch = [0xAA_u8; 16];
        let mut output = ColumnOutput::new(&mut batch);
        assert_eq!(
            reader.read(ChunkBytes::new(&bad_chunk, 0), &mut codecs, &mut output, 4),
            Err(ReadError::Page {
                offset: 0,
                source: PageError::Checksum {
                    expected: bad_crc,
                    found: corrupt_found,
                },
            })
        );
        assert_eq!(batch, [0xAA_u8; 16]);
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

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, Codec::Uncompressed);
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
        assert!(reader.page.is_some_and(|page| page.ready.is_some()));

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
        let mut partial_reader = reader_for_raw_chunk(bad_prefix.len(), 4, Codec::Uncompressed);
        let partial_skip = partial_reader
            .skip(ChunkBytes::new(&bad_prefix, 0), &mut codecs, 2)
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

        let mut skip_reader = reader_for_raw_chunk(bad_prefix.len(), 4, Codec::Uncompressed);
        let header_only = &bad_prefix[..usize::try_from(body_start).unwrap()];
        let full_skip = skip_reader
            .skip(ChunkBytes::new(header_only, 0), &mut codecs, 4)
            .unwrap();
        assert_eq!(
            (full_skip.row_count(), full_skip.stopped()),
            (4, Stopped::Done)
        );

        let mut unchecked_reader = reader_for_raw_chunk(bad_prefix.len(), 4, Codec::Uncompressed);
        unchecked_reader.options = ReadOptions::new().with_verify_checksums(false);
        let mut full = [0_u8; 16];
        let mut full_out = ColumnOutput::new(&mut full);
        let unchecked = unchecked_reader
            .read(
                ChunkBytes::new(&bad_prefix, 0),
                &mut codecs,
                &mut full_out,
                4,
            )
            .unwrap();
        assert_eq!(
            (unchecked.row_count(), unchecked.stopped()),
            (4, Stopped::Done)
        );
        assert_eq!(full, &bad_prefix[usize::try_from(body_start).unwrap()..]);
    }

    #[test]
    fn byte_array_trailing_bytes_in_page_are_rejected() {
        let body = [0_u8; 12];
        let mut chunk = v2_page_header(2, 12, 12, false, None);
        chunk.extend_from_slice(&body);

        let mut reader = reader_for_raw_chunk(chunk.len(), 2, Codec::Uncompressed);
        reader.value_kind = Some(ValueKind::ByteArray);
        let mut codecs = Codecs::new();
        let mut values = [0_u8; 16];
        let mut offsets = [0_u8; 12];
        let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
        assert_eq!(
            reader.read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 2),
            Err(ReadError::Page {
                offset: 0,
                source: PageError::ValuesSize {
                    values: 2,
                    expected: 8,
                    found: 12,
                },
            })
        );
    }

    #[test]
    fn byte_array_32_bit_offset_cap_triggers_output_full() {
        let mut body = Vec::new();
        body.extend_from_slice(&4_u32.to_le_bytes());
        body.extend_from_slice(b"abcd");
        let mut chunk = v2_page_header(1, 8, 8, false, None);
        chunk.extend_from_slice(&body);

        let mut reader = reader_for_raw_chunk(chunk.len(), 1, Codec::Uncompressed);
        reader.value_kind = Some(ValueKind::ByteArray);
        let mut codecs = Codecs::new();
        let mut values = [0_u8; 16];
        let mut offsets = [0_u8; 12];
        let mut output = ColumnOutput {
            values: &mut values,
            offsets: Some(&mut offsets),
            validity: None,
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
    fn partial_skip_into_compressed_byte_array_dict_page_restores_scratch_on_read() {
        // Dictionary page: 2 strings ["foo", "bar"], Snappy-compressed.
        let mut dict_plain = Vec::new();
        for s in [b"foo", b"bar"] {
            dict_plain.extend_from_slice(&3_u32.to_le_bytes());
            dict_plain.extend_from_slice(s);
        }
        let dict_comp = snap::raw::Encoder::new().compress_vec(&dict_plain).unwrap();
        let mut chunk = dict_page_header(
            2,
            i32::try_from(dict_plain.len()).unwrap(),
            i32::try_from(dict_comp.len()).unwrap(),
            0, // PLAIN
            None,
        );
        chunk.extend_from_slice(&dict_comp);

        // Data page V2: 4 required rows with indices [0, 1, 0, 1], bit_width = 1,
        // 1 bit-packed group of 8 values = [0b0000_1010] (indices 0,1,0,1,0,0,0,0).
        let rle_plain = [1_u8, 3, 0b0000_1010];
        let rle_comp = snap::raw::Encoder::new().compress_vec(&rle_plain).unwrap();
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 4,
            null_count: 0,
            def_levels_size: 0,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: i32::try_from(rle_plain.len()).unwrap(),
            compressed_size: i32::try_from(rle_comp.len()).unwrap(),
            is_compressed: true,
            crc: None,
        }));
        chunk.extend_from_slice(&rle_comp);

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, Codec::Snappy);
        reader.value_kind = Some(ValueKind::ByteArray);
        let mut codecs = Codecs::new();

        // Skip 1 row: defers dictionary into Pending, decompresses data page into scratch,
        // and advances RLE decoder by 1.
        let skipped = reader
            .skip(ChunkBytes::new(&chunk, 0), &mut codecs, 1)
            .unwrap();
        assert_eq!((skipped.row_count(), skipped.stopped()), (1, Stopped::Done));
        assert!(matches!(reader.dict_state, DictionaryState::Pending(_)));

        // Read remaining 3 rows: loads compressed BYTE_ARRAY dict (using scratch),
        // restores data page in scratch, and yields ["bar", "foo", "bar"].
        let mut values = [0_u8; 16];
        let mut offsets = [0_u8; 16];
        let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
        let progress = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 3)
            .unwrap();
        assert_eq!(
            (progress.row_count(), progress.stopped()),
            (3, Stopped::Done)
        );
        assert_eq!(&values[..9], b"barfoobar");
        let off: Vec<i32> = offsets
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(i32::from_le_bytes)
            .collect();
        assert_eq!(off, vec![0, 3, 6, 9]);
    }

    #[test]
    fn dictionary_framing_errors_are_reported_cleanly() {
        // Dictionary data page without a preceding dictionary page -> DictionaryMissing.
        let rle_plain = [1_u8, 4, 0];
        let mut missing_dict = v2_encoded_page_header(&V2HeaderSpec {
            value_count: 2,
            null_count: 0,
            def_levels_size: 0,
            encoding: 8,
            uncompressed_size: 3,
            compressed_size: 3,
            is_compressed: false,
            crc: None,
        });
        missing_dict.extend_from_slice(&rle_plain);
        let mut reader = reader_for_raw_chunk(missing_dict.len(), 2, Codec::Uncompressed);
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 8];
        let mut output = ColumnOutput::new(&mut batch);
        assert_eq!(
            reader.read(
                ChunkBytes::new(&missing_dict, 0),
                &mut codecs,
                &mut output,
                2
            ),
            Err(ReadError::Page {
                offset: 0,
                source: PageError::DictionaryMissing,
            })
        );

        // Two dictionary pages in one chunk -> UnexpectedDictionary.
        let dict_body = 42_i32.to_le_bytes();
        let dict_hdr = dict_page_header(1, 4, 4, 0, None);
        let second_offset = (dict_hdr.len() + dict_body.len()) as u64;
        let mut dup_dict = Vec::new();
        dup_dict.extend_from_slice(&dict_hdr);
        dup_dict.extend_from_slice(&dict_body);
        dup_dict.extend_from_slice(&dict_hdr);
        dup_dict.extend_from_slice(&dict_body);
        let mut dup_reader = reader_for_raw_chunk(dup_dict.len(), 2, Codec::Uncompressed);
        let mut dup_output = ColumnOutput::new(&mut batch);
        assert_eq!(
            dup_reader.read(
                ChunkBytes::new(&dup_dict, 0),
                &mut codecs,
                &mut dup_output,
                2
            ),
            Err(ReadError::Page {
                offset: second_offset,
                source: PageError::UnexpectedDictionary,
            })
        );

        // PLAIN data page in dictionary-codes mode -> DictionaryFallback.
        let mut fallback = Vec::new();
        fallback.extend_from_slice(&dict_hdr);
        fallback.extend_from_slice(&dict_body);
        let plain_offset = fallback.len() as u64;
        fallback.extend_from_slice(&v2_page_header(2, 8, 8, false, None));
        fallback.extend_from_slice(&[0_u8; 8]);
        let mut fallback_reader = reader_for_raw_chunk(fallback.len(), 2, Codec::Uncompressed);
        fallback_reader.dictionary_codes = true;
        let mut dict_buf = [0_u8; 4];
        let mut dict_out = ColumnOutput::new(&mut dict_buf);
        fallback_reader
            .read_dictionary(ChunkBytes::new(&fallback, 0), &mut codecs, &mut dict_out)
            .unwrap();
        let mut codes_buf = [0_u8; 2];
        let mut codes_out = ColumnOutput::new(&mut codes_buf);
        assert_eq!(
            fallback_reader.read(
                ChunkBytes::new(&fallback, 0),
                &mut codecs,
                &mut codes_out,
                2
            ),
            Err(ReadError::Page {
                offset: plain_offset,
                source: PageError::DictionaryFallback,
            })
        );
    }

    fn header_plus(header_len: u64, extra: usize) -> usize {
        usize::try_from(header_len).unwrap() + extra
    }
}
