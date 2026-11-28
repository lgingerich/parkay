//! [`ColumnReader`]: decoding one column chunk into the caller's buffers.

use super::chunk::{Chunk, ValueKind, ValueWidth};
use super::errors::ReadError;
use super::framing::{PageFormat, parse_data_page, validate_page_header_sizes};
use super::options::ReadOptions;
use super::output::{ChunkBytes, ColumnOutput, Progress, Stopped};
use super::page::{
    ActivePage, ByteArrayTarget, PendingPage, PrepareContext, Prepared, ReadyPage, RowTarget,
};
use crate::kernel::fill_bits;
use crate::limits::Limits;
use crate::page::{Codec, Codecs, page_frame};

/// The fewest bytes asked for when a page header is not in the bytes passed. Each
/// further request for the same header doubles what was passed.
const HEADER_FETCH_SIZE_MIN: u64 = 256;

/// Reads one column, chunk after chunk, into buffers the caller owns.
///
/// Keep one per column and reuse it across column chunks and files: call
/// [`begin`](Self::begin) for each chunk, then [`read`](Self::read) or
/// [`skip`](Self::skip) until the chunk ends. A reader holds positions and counts, and
/// no reference to the chunk's bytes, so the same bytes are passed to every call.
///
/// A reader performs no I/O, starts no threads, and shares nothing: each call runs to
/// its end on the thread that made it. It allocates only to grow its scratch for a page
/// larger than any it has decompressed before.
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
    /// How the chunk's pages are compressed.
    codec: Codec,
    /// Whether page CRC-32 checksums are verified when headers carry them.
    verify_checksums: bool,
    /// Whether decoded `BYTE_ARRAY` values are validated as UTF-8.
    validate_utf8: bool,
    /// The limit a page's decompressed size is checked against.
    limits: Limits,
    /// Current non-empty data page being read or skipped, if any.
    page: Option<ActivePage>,
    /// A decompressed page. Kept at its high-water length so pages after the first do
    /// not reallocate or zero-fill.
    scratch: Vec<u8>,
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
        self.codec = chunk.codec();
        self.verify_checksums = options.verify_checksums();
        self.validate_utf8 = options.validate_utf8();
        self.limits = *limits;
        self.page = None;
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
    /// When [`ReadOptions::verify_checksums`] is enabled (the default) and a page header
    /// carries a CRC-32 checksum, the page's stored bytes are verified once before any
    /// row of that page is decoded or copied into `output`.
    ///
    /// A compressed fixed-width page that the rest of the batch has room for and needs no
    /// post-decode spreading (a required page, or an all-valid version 2 nullable page)
    /// is decompressed straight into `output`. Any other is decompressed into the
    /// reader's scratch and decoded out as it is asked for.
    ///
    /// # Errors
    ///
    /// Returns an error if `output` lacks an offsets buffer for a `BYTE_ARRAY` column or
    /// a validity buffer for a nullable column, if its buffers cannot hold the rows asked
    /// for (in which case nothing is read), if a `BYTE_ARRAY` value contains invalid
    /// UTF-8 when [`ReadOptions::validate_utf8`] is enabled, or if a page is malformed,
    /// fails its checksum, or uses something Parkay does not read yet. After a page error
    /// the chunk cannot be read further. The rows `output` counts are as they were before
    /// the call, and the bytes of the buffers past them may have been written to.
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
        let total_rows = u64::from(output.row_count) + u64::from(row_count);
        let mut validity = output.validity.as_deref_mut();
        let (rows, nulls, bytes_written, stopped) = match value_kind {
            ValueKind::Fixed(value_width) => {
                if validity.is_none() && self.nullable {
                    return Err(ReadError::ValidityMissing);
                }
                let out =
                    slice_values_batch(output.values, output.row_count, row_count, value_width)?;
                if let Some(validity) = validity.as_deref() {
                    check_validity_len(validity, total_rows)?;
                }
                // A required column's pages are all valid, so its validity (when the
                // caller asks for one) is filled once for the whole batch after the pages
                // are read. `read_fixed_pages` has this one call site so it inlines here
                // (measured: `int32`).
                let target = RowTarget {
                    values: out,
                    validity: if self.nullable {
                        validity.as_deref_mut()
                    } else {
                        None
                    },
                    bit_offset: output.row_count as usize,
                    row_count,
                };
                let (rows, nulls, stopped) =
                    self.read_fixed_pages(bytes, codecs, value_width, target)?;
                (
                    rows,
                    nulls,
                    u64::from(rows) * u64::from(value_width.bytes()),
                    stopped,
                )
            }
            ValueKind::ByteArray => {
                let Some(offsets) = output.offsets.as_deref_mut() else {
                    return Err(ReadError::OffsetsMissing);
                };
                if validity.is_none() && self.nullable {
                    return Err(ReadError::ValidityMissing);
                }
                let out_offsets = slice_offsets_batch(offsets, output.row_count, row_count)?;
                if let Some(validity) = validity.as_deref() {
                    check_validity_len(validity, total_rows)?;
                }
                let (out_values, base_offset) =
                    slice_byte_array_values(output.values, output.values_size);
                let target = ByteArrayTarget {
                    values: out_values,
                    offsets: out_offsets,
                    validity: if self.nullable {
                        validity.as_deref_mut()
                    } else {
                        None
                    },
                    bit_offset: output.row_count as usize,
                    base_offset,
                    row_count,
                    validate_utf8: self.validate_utf8,
                };
                let (rows, nulls, written, stopped) =
                    self.read_byte_array_pages(bytes, codecs, target)?;
                (rows, nulls, written as u64, stopped)
            }
        };
        if !self.nullable
            && let Some(validity) = validity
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

    /// Unified page-reading loop for required (`target.validity == None`) and nullable
    /// (`target.validity == Some`) PLAIN fixed-width columns.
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
        let mut rows = 0_u32;
        let mut nulls = 0_u32;
        // Bounded: every pass reads at least one row, starts a page (after which the next
        // pass reads from it), or leaves the loop.
        let stopped = loop {
            if rows == row_count {
                break Stopped::Done;
            }
            // The page is used in place: copying it out of `self.page` and back each
            // batch cost about 1% of `int32` reads.
            let Some(page) = &mut self.page else {
                // Started pages are taken from `self.page` on the next pass.
                if let Some(stop) = self.next_page(bytes, ValueKind::Fixed(value_width))? {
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
                let direct = (wanted == page.value_count).then(|| RowTarget {
                    values: &mut out[..row_bytes],
                    validity: validity.as_deref_mut(),
                    bit_offset: dst_bit_offset,
                    row_count: page.value_count,
                });
                let mut context = PrepareContext {
                    value_kind: ValueKind::Fixed(value_width),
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
                .decode_fixed_rows(buf, page_target, value_width, page.value_count, is_page_end)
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

    /// Page-reading loop for required and nullable PLAIN `BYTE_ARRAY` columns.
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
            let Some(page) = &mut self.page else {
                if let Some(stop) = self.next_page(bytes, ValueKind::ByteArray)? {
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
    /// decompressed, so `bytes` need only hold its header. Skipping *partway* into a
    /// nullable page or a `BYTE_ARRAY` page decodes its definition levels and/or length
    /// prefixes so the values cursor lands at the right value, which requires that page's
    /// stored bytes and decompresses it if compressed. The call stops early, and says
    /// why, at the end of the chunk or when `bytes` does not hold what comes next.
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
                if let Some(stop) = self.next_page(bytes, value_kind)? {
                    break stop;
                }
                continue;
            };
            let count = (row_count - rows).min(page.value_count_left);
            if count == page.value_count_left {
                // Whole-page skip (or skip to page end): `self.position` already points
                // at the next page header, so drop the page without touching its body,
                // CRC, or decompressor.
                self.page = None;
                rows += count;
                continue;
            }
            if page.ready.is_none()
                && matches!(value_kind, ValueKind::Fixed(_))
                && page.pending.format == PageFormat::Required
            {
                // Partial skip on a pending fixed-width required page defers CRC
                // verification and decompression until a subsequent `read` touches the
                // page.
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

    /// Starts the next non-empty data page into `self.page`, passing over empty and index
    /// pages, or returns why progress must stop.
    ///
    /// Kept out of line so header decoding stays out of the per-batch loops of `read`
    /// and `skip`.
    #[inline(never)]
    fn next_page(
        &mut self,
        bytes: ChunkBytes<'_>,
        value_kind: ValueKind,
    ) -> Result<Option<Stopped>, ReadError> {
        // Bounded: each step returns, starts a page, or consumes a header (advancing
        // `self.position`).
        while self.page.is_none() {
            if self.value_count_left == 0 {
                return Ok(Some(Stopped::ChunkEnd));
            }
            if let Some(stop) = self.page_begin(bytes, value_kind)? {
                return Ok(Some(stop));
            }
        }
        Ok(None)
    }

    /// Decodes the header at `self.position` and starts its page in `self.page`, or
    /// passes over it (an index page or an empty data page).
    ///
    /// Advances `self.position` to the next page header whenever a complete header is
    /// consumed; leaves `self.position` unchanged when header bytes are missing.
    fn page_begin(
        &mut self,
        bytes: ChunkBytes<'_>,
        value_kind: ValueKind,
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

        let Some(parsed) = parse_data_page(&header, self.nullable, self.codec, offset)? else {
            self.position = next_page_offset;
            return Ok(None);
        };
        validate_page_header_sizes(&header, &parsed, value_kind, self.value_count_left)
            .map_err(page_error)?;

        self.position = next_page_offset;
        self.value_count_left -= u64::from(parsed.value_count);

        if parsed.value_count == 0 {
            // Nothing to read, and for a compressed page nothing to decompress.
            return Ok(None);
        }

        let crc = if self.verify_checksums {
            header.crc
        } else {
            None
        };
        // A page with nothing to verify or decompress starts ready, which saves the
        // pending-to-ready transition on every page of the plainest chunks (measured:
        // `int32_small_pages`).
        let ready = (crc.is_none() && !parsed.compressed && parsed.format == PageFormat::Required)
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
                format: parsed.format,
            },
            ready,
        });
        Ok(None)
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

/// Validates that `values` can hold `initial_row_count + row_count` values of width
/// `value_width` (capped at `u32::MAX` total rows so `ColumnOutput::row_count` cannot
/// overflow) and returns the mutable slice for the new batch.
fn slice_values_batch(
    values: &mut [u8],
    initial_row_count: u32,
    row_count: u32,
    value_width: ValueWidth,
) -> Result<&mut [u8], ReadError> {
    let total_rows = u64::from(initial_row_count) + u64::from(row_count);
    let width = u64::from(value_width.bytes());
    let needed = total_rows * width;
    let found = (values.len() as u64).min(u64::from(u32::MAX) * width);
    if needed > found {
        return Err(ReadError::OutputTooSmall { needed, found });
    }
    let stride = value_width.bytes_usize();
    let batch_start = initial_row_count as usize * stride;
    let batch_size = row_count as usize * stride;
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
    use crate::page::PageError;
    use crate::thrift::test_support::{Value, encoded};

    fn v2_page_header(
        value_count: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        is_compressed: bool,
        crc: Option<u32>,
    ) -> Vec<u8> {
        v2_nullable_page_header(
            value_count,
            0,
            0,
            uncompressed_size,
            compressed_size,
            is_compressed,
            crc,
        )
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
        let data_v2 = vec![
            (1, Value::I32(value_count)),
            (2, Value::I32(null_count)),
            (3, Value::I32(value_count)),
            (4, Value::I32(0)), // PLAIN
            (5, Value::I32(def_levels_size)),
            (6, Value::I32(0)),
            (7, Value::Bool(is_compressed)),
        ];
        let mut fields = vec![
            (1, Value::I32(3)), // DATA_PAGE_V2
            (2, Value::I32(uncompressed_size)),
            (3, Value::I32(compressed_size)),
        ];
        if let Some(crc) = crc {
            fields.push((4, Value::I32(crc.cast_signed())));
        }
        fields.push((8, Value::Struct(data_v2)));
        encoded(&Value::Struct(fields))
    }

    fn reader_for_raw_chunk(chunk_len: usize, value_count: u64, codec: Codec) -> ColumnReader {
        ColumnReader {
            position: 0,
            chunk_end: chunk_len as u64,
            value_count_left: value_count,
            value_kind: Some(ValueKind::Fixed(ValueWidth::Four)),
            nullable: false,
            codec,
            verify_checksums: true,
            validate_utf8: false,
            limits: Limits::new(),
            page: None,
            scratch: Vec::new(),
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
        // First page: 0 values, compressed_size = 1 (valid empty Snappy block or arbitrary
        // byte). Second page: 2 uncompressed values.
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
        // Single RLE run of 4 ones: header = 4 << 1 = 8, value = 1.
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
        // Single RLE run of 4 zeros: header = 4 << 1 = 8, value = 0.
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

        // Classification rejects an RLE value > 1 (run of 4 twos: header = 4 << 1 = 8, value = 2).
        let out_of_range = make_v2_chunk(&[8, 2], 16);
        assert_eq!(
            read_v2(&out_of_range),
            Err(ReadError::Rle {
                offset: 0,
                source: RleError::ValueOutOfRange { value: 2, max: 1 },
            })
        );

        // Classification rejects a truncated RLE varint header.
        let truncated = make_v2_chunk(&[0x80], 16);
        assert_eq!(
            read_v2(&truncated),
            Err(ReadError::Rle {
                offset: 0,
                source: RleError::UnexpectedEof,
            })
        );

        // Mixed page (2 valid rows, then truncated varint) fails during both decode and partial skip.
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

        // Valid CRC succeeds on both direct and scratch paths.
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

        // Corrupt CRC fails with `PageError::Checksum` even on corrupt compressed bytes,
        // and leaves the caller's output buffer untouched on the direct path.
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

        // Passing only half the page body requests the full page before writing any row.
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

        // Once the full page is given, reading in two batches verifies the CRC once and
        // yields all values.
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

        // Corrupting a byte in the skipped prefix is still caught when reading the tail.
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

        // Skipping the whole corrupt page succeeds without needing its body bytes.
        let mut skip_reader = reader_for_raw_chunk(bad_prefix.len(), 4, Codec::Uncompressed);
        let header_only = &bad_prefix[..usize::try_from(body_start).unwrap()];
        let full_skip = skip_reader
            .skip(ChunkBytes::new(header_only, 0), &mut codecs, 4)
            .unwrap();
        assert_eq!(
            (full_skip.row_count(), full_skip.stopped()),
            (4, Stopped::Done)
        );

        // Disabling checksum verification reads past the bad CRC.
        let mut unchecked_reader = reader_for_raw_chunk(bad_prefix.len(), 4, Codec::Uncompressed);
        unchecked_reader.verify_checksums = false;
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
        // Two empty strings (8 bytes) in a page declaring 12 bytes of values.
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
        // Simulate a batch already at `i32::MAX - 2` value bytes: only 2 bytes of 32-bit
        // offset headroom remain, so a 4-byte string must trigger `Stopped::OutputFull`.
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

    fn header_plus(header_len: u64, extra: usize) -> usize {
        usize::try_from(header_len).unwrap() + extra
    }
}
