//! [`ColumnReader`]: decoding one column chunk into the caller's buffers.

use super::chunk::Chunk;
use super::errors::{ReadError, Unsupported};
use super::options::ReadOptions;
use super::output::{ChunkBytes, ColumnOutput, Progress, Stopped};
use crate::limits::Limits;
use crate::metadata::Encoding;
use crate::page::header::PageKind;
use crate::page::{Codec, Codecs, PageError, page_frame, verify_checksum};

/// The fewest bytes asked for when a page header is not in the bytes passed. Each
/// further request for the same header doubles what was passed.
const HEADER_FETCH_SIZE_MIN: u64 = 256;

/// What happened when the reader looked for its next page.
enum Paged {
    /// A data page was started.
    Started,
    /// A page that holds no rows was passed over.
    Skipped,
    /// The header is not in the bytes passed; `end` is how far to fetch.
    Missing { end: u64 },
}

/// Where the values of the current page are.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum PageBody {
    /// In the file's bytes as they are, the next unread one at `position`.
    #[default]
    Stored,
    /// Compressed in the file's bytes, `size` bytes starting at `position`, and not
    /// decompressed yet. A page stays like this until a read needs its values, so a
    /// page that is skipped whole is never decompressed.
    Compressed { size: u32 },
    /// Decompressed into the reader's scratch, all of them. `position` is past the
    /// page.
    Scratch,
}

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
    /// Offset in the file of the next byte not yet consumed: a page header when
    /// `page_value_count_left` is zero, and otherwise as [`PageBody`] says.
    position: u64,
    /// Offset in the file of the byte after the chunk's last.
    chunk_end: u64,
    /// Offset in the file of the current page's header, for errors.
    page_offset: u64,
    /// Offset in the file where the current page's body begins, kept so a CRC-32 can be
    /// verified over the whole page even after a partial [`skip`](Self::skip).
    page_body_offset: u64,
    /// Values of the chunk in pages not yet started.
    value_count_left: u64,
    /// Values in the current page.
    page_value_count: u32,
    /// Values of the current page not yet read or skipped.
    page_value_count_left: u32,
    /// Bytes one value takes, in a page and in the output.
    value_size: u32,
    /// Unverified CRC-32 checksum of the current page, cleared once verified.
    page_crc: Option<u32>,
    /// Where the current page's values are.
    page_body: PageBody,
    /// How the chunk's pages are compressed.
    codec: Codec,
    /// Whether page CRC-32 checksums are verified when headers carry them.
    verify_checksums: bool,
    /// The limit a page's decompressed size is checked against.
    limits: Limits,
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
        self.page_offset = range.start;
        self.page_body_offset = range.start;
        self.value_count_left = chunk.value_count();
        self.page_value_count = 0;
        self.page_value_count_left = 0;
        self.value_size = chunk.value_size();
        self.page_crc = None;
        self.page_body = PageBody::Stored;
        self.codec = chunk.codec();
        self.verify_checksums = options.verify_checksums();
        self.limits = *limits;
    }

    /// Decodes up to `row_count` rows into `output`, after the rows already in it,
    /// crossing from page to page as needed.
    ///
    /// `bytes` must hold the same bytes of the file on every call for one chunk. The
    /// call stops early, and says why, at the end of the chunk or when `bytes` does not
    /// hold what comes next; the rows it wrote stay written.
    ///
    /// When [`ReadOptions::verify_checksums`] is enabled (the default) and a page header
    /// carries a CRC-32 checksum, the page's stored bytes are verified once before any
    /// row of that page is decoded or copied into `output`.
    ///
    /// A compressed page that the rest of the batch has room for is decompressed
    /// straight into `output`. Any other is decompressed into the reader's scratch and
    /// copied out as it is asked for.
    ///
    /// # Errors
    ///
    /// Returns an error if `output` cannot hold the rows asked for, in which case
    /// nothing is read, or if a page is malformed, fails its checksum, or uses something
    /// Parkay does not read yet. After a page error the chunk cannot be read further.
    /// The rows `output` counts are as they were before the call, and the bytes of the
    /// buffer past them may have been written to.
    pub fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_>,
        row_count: u32,
    ) -> Result<Progress, ReadError> {
        let value_size = self.value_size as usize;
        // `output.row_count` is a `u32`, so cap what `found` can address to `u32::MAX`
        // rows: `output.row_count + row_count` is then proven to fit in a `u32` whenever
        // `self.value_size > 0`.
        let needed =
            (u64::from(output.row_count) + u64::from(row_count)) * u64::from(self.value_size);
        let found =
            (output.values.len() as u64).min(u64::from(u32::MAX) * u64::from(self.value_size));
        if needed > found {
            return Err(ReadError::OutputTooSmall { needed, found });
        }
        // The check above proves `batch_start + batch_size <= output.values.len()` once
        // for the whole call; every `out.split_at_mut` in the loop then advances `out`
        // with a single bounds check instead of double-slicing (`out[..n]` + `out[n..]`).
        let batch_start = output.row_count as usize * value_size;
        let batch_size = row_count as usize * value_size;
        let mut out = &mut output.values[batch_start..batch_start + batch_size];
        let mut rows = 0_u32;
        // Bounded: every pass reads at least one row, consumes at least the byte of a
        // page header, decompresses the current page, or leaves the loop.
        let stopped = loop {
            if rows == row_count {
                break Stopped::Done;
            }
            if self.page_value_count_left == 0 {
                if self.value_count_left == 0 {
                    break Stopped::ChunkEnd;
                }
                match self.page_begin(bytes)? {
                    Paged::Started | Paged::Skipped => continue,
                    Paged::Missing { end } => {
                        break Stopped::MissingBytes {
                            start: self.position,
                            end,
                        };
                    }
                }
            }
            let wanted = (row_count - rows).min(self.page_value_count_left);
            let count = match self.page_body {
                PageBody::Stored => {
                    // When `page_crc` is `None` (no header CRC, verification disabled, or
                    // batches after the first on a page), `read_stored` performs the sole
                    // slice check on `bytes`. When `Some`, the whole page is sliced once
                    // for CRC before `read_stored` copies the requested slice.
                    if let Some(expected) = self.page_crc {
                        let page_size = self.page_value_count as usize * value_size;
                        let Some(body) = bytes.from(self.page_body_offset).get(..page_size) else {
                            break Stopped::MissingBytes {
                                start: self.page_body_offset,
                                end: self.page_body_offset + page_size as u64,
                            };
                        };
                        self.verify_page_crc(body, expected)?;
                    }
                    let Some((copied, rest)) = self.read_stored(bytes, out, wanted, value_size)
                    else {
                        break Stopped::MissingBytes {
                            start: self.position,
                            end: self.position
                                + u64::from(self.page_value_count_left)
                                    * u64::from(self.value_size),
                        };
                    };
                    out = rest;
                    copied
                }
                PageBody::Compressed { size } => {
                    // Slice the compressed page once and pass that exact slice to both
                    // CRC verification and the codec (`decompress_page`), which rely on
                    // `crc32fast` and each codec for inner bounds checks.
                    let Some(body) = bytes.from(self.position).get(..size as usize) else {
                        break Stopped::MissingBytes {
                            start: self.position,
                            end: self.position + u64::from(size),
                        };
                    };
                    let page_size = self.page_value_count as usize * value_size;
                    // `wanted` is the whole page only when none of it has been read or
                    // skipped and the batch has room for all of it. The decompressed
                    // page is then exactly the bytes the output wants, so it is
                    // decompressed straight there (`docs/perf/column-read.md`).
                    if wanted == self.page_value_count {
                        let (dest, rest) = out.split_at_mut(page_size);
                        self.decompress_page(codecs, body, Some(dest), page_size, size)?;
                        out = rest;
                        wanted
                    } else {
                        self.decompress_page(codecs, body, None, page_size, size)?;
                        continue;
                    }
                }
                PageBody::Scratch => {
                    let done = self.page_value_count - self.page_value_count_left;
                    let from = done as usize * value_size;
                    let size = wanted as usize * value_size;
                    let (dest, rest) = out.split_at_mut(size);
                    dest.copy_from_slice(&self.scratch[from..from + size]);
                    out = rest;
                    wanted
                }
            };
            self.page_value_count_left -= count;
            rows += count;
        };
        output.row_count += rows;
        Ok(Progress {
            row_count: rows,
            stopped,
        })
    }

    /// Copies up to `wanted` uncompressed PLAIN fixed-width values into `out`, advancing
    /// `self.position` and returning the copied row count with the remaining tail of
    /// `out`. Returns `None` when `bytes` does not hold even one value.
    fn read_stored<'a>(
        &mut self,
        bytes: ChunkBytes<'_>,
        out: &'a mut [u8],
        wanted: u32,
        value_size: usize,
    ) -> Option<(u32, &'a mut [u8])> {
        let input = bytes.from(self.position);
        let size = wanted as usize * value_size;
        // PLAIN fixed-width values are already in the output's layout. Check for the
        // whole slice first so normal reads avoid a runtime division.
        let (count, copy_size) = if input.len() >= size {
            (wanted, size)
        } else {
            let held = u32::try_from(input.len() / value_size).unwrap_or(u32::MAX);
            if held == 0 {
                return None;
            }
            debug_assert!(held < wanted);
            (held, held as usize * value_size)
        };
        let (dest, rest) = out.split_at_mut(copy_size);
        dest.copy_from_slice(&input[..copy_size]);
        self.position += copy_size as u64;
        Some((count, rest))
    }

    /// Verifies `body` against `expected` and clears `self.page_crc`.
    fn verify_page_crc(&mut self, body: &[u8], expected: u32) -> Result<(), ReadError> {
        verify_checksum(body, expected).map_err(|source| ReadError::Page {
            offset: self.page_offset,
            source,
        })?;
        self.page_crc = None;
        Ok(())
    }

    /// Verifies any pending CRC-32 on `body`, decompresses `body` straight into
    /// `direct_dest` (or into `self.scratch` when `None`), and advances `self.position`
    /// past the compressed page.
    fn decompress_page(
        &mut self,
        codecs: &mut Codecs,
        body: &[u8],
        direct_dest: Option<&mut [u8]>,
        page_size: usize,
        compressed_size: u32,
    ) -> Result<(), ReadError> {
        if let Some(expected) = self.page_crc {
            self.verify_page_crc(body, expected)?;
        }
        let direct = direct_dest.is_some();
        let dest = if let Some(dest) = direct_dest {
            dest
        } else {
            if self.scratch.len() < page_size {
                self.scratch.resize(page_size, 0);
            }
            &mut self.scratch[..page_size]
        };
        let offset = self.page_offset;
        codecs
            .decompress(self.codec, body, dest)
            .map_err(|source| ReadError::Page { offset, source })?;
        if !direct {
            self.page_body = PageBody::Scratch;
        }
        self.position += u64::from(compressed_size);
        Ok(())
    }

    /// Passes over up to `row_count` rows without decoding them.
    ///
    /// Only page headers are read, so `bytes` need not hold the values skipped, and a
    /// page that is skipped whole is neither checksummed nor decompressed. The call
    /// stops early, and says why, at the end of the chunk or when `bytes` does not hold
    /// the next page header.
    ///
    /// # Errors
    ///
    /// Returns an error if a page is malformed or uses something Parkay does not read
    /// yet. After a page error the chunk cannot be read further.
    // Note: `codecs` is unused so far. It is taken now because skipping rows of a page
    // whose levels are compressed needs them decompressed, which nullable columns bring.
    pub fn skip(
        &mut self,
        bytes: ChunkBytes<'_>,
        _codecs: &mut Codecs,
        row_count: u32,
    ) -> Result<Progress, ReadError> {
        let mut rows = 0_u32;
        // Bounded as in `read`.
        let stopped = loop {
            if rows == row_count {
                break Stopped::Done;
            }
            if self.page_value_count_left == 0 {
                if self.value_count_left == 0 {
                    break Stopped::ChunkEnd;
                }
                match self.page_begin(bytes)? {
                    Paged::Started | Paged::Skipped => continue,
                    Paged::Missing { end } => {
                        break Stopped::MissingBytes {
                            start: self.position,
                            end,
                        };
                    }
                }
            }
            let count = (row_count - rows).min(self.page_value_count_left);
            self.page_value_count_left -= count;
            match self.page_body {
                PageBody::Stored => {
                    self.position += u64::from(count) * u64::from(self.value_size);
                }
                // The values skipped are found by their place in the page once it is
                // decompressed. A page skipped to its end never is.
                PageBody::Compressed { size } => {
                    if self.page_value_count_left == 0 {
                        self.position += u64::from(size);
                    }
                }
                PageBody::Scratch => {}
            }
            debug_assert!(self.position <= self.chunk_end);
            rows += count;
        };
        Ok(Progress {
            row_count: rows,
            stopped,
        })
    }

    /// Decodes the header at `position` and starts or passes over its page.
    fn page_begin(&mut self, bytes: ChunkBytes<'_>) -> Result<Paged, ReadError> {
        debug_assert_eq!(self.page_value_count_left, 0);
        debug_assert!(self.position <= self.chunk_end);
        let offset = self.position;
        let page_error = |source| ReadError::Page { offset, source };
        let unsupported = |feature| ReadError::Unsupported { offset, feature };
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
            return Ok(Paged::Missing {
                end: self.position + fetch_size.min(chunk_size_left),
            });
        };
        let header = frame.header;
        let (value_count, encoding, compressed) = match header.kind {
            PageKind::Index => {
                self.position += u64::from(frame.header_size) + u64::from(header.compressed_size);
                return Ok(Paged::Skipped);
            }
            PageKind::Dictionary(_) => return Err(unsupported(Unsupported::DictionaryPage)),
            PageKind::Data(page) => (
                page.value_count,
                page.encoding,
                self.codec != Codec::Uncompressed,
            ),
            PageKind::DataV2(page) => {
                // A required flat column has no levels and no nulls, and a row per value.
                let levels_size =
                    page.definition_levels_size != 0 || page.repetition_levels_size != 0;
                if levels_size || page.null_count != 0 || page.row_count != page.value_count {
                    return Err(page_error(PageError::LevelsInvalid));
                }
                // A version 2 page says for itself whether its values are compressed.
                let compressed = self.codec != Codec::Uncompressed && page.is_compressed;
                (page.value_count, page.encoding, compressed)
            }
        };
        match encoding {
            Encoding::Plain => {}
            Encoding::PlainDictionary
            | Encoding::Rle
            | Encoding::BitPacked
            | Encoding::DeltaBinaryPacked
            | Encoding::DeltaLengthByteArray
            | Encoding::DeltaByteArray
            | Encoding::RleDictionary
            | Encoding::ByteStreamSplit
            | Encoding::Alp => return Err(unsupported(Unsupported::Encoding(encoding))),
        }
        if !compressed && header.compressed_size != header.uncompressed_size {
            return Err(page_error(PageError::SizesDiffer {
                compressed: header.compressed_size,
                uncompressed: header.uncompressed_size,
            }));
        }
        if u64::from(value_count) > self.value_count_left {
            return Err(page_error(PageError::ValueCount {
                found: value_count,
                left: self.value_count_left,
            }));
        }
        // The decompressed page is the values and nothing else.
        let expected = u64::from(value_count) * u64::from(self.value_size);
        if expected != u64::from(header.uncompressed_size) {
            return Err(page_error(PageError::ValuesSize {
                values: value_count,
                expected,
                found: header.uncompressed_size,
            }));
        }
        self.page_offset = offset;
        self.position += u64::from(frame.header_size);
        self.page_body_offset = self.position;
        self.value_count_left -= u64::from(value_count);
        self.page_value_count = value_count;
        self.page_value_count_left = value_count;
        self.page_crc = if self.verify_checksums {
            header.crc
        } else {
            None
        };
        if value_count == 0 {
            // Nothing to read, and for a compressed page nothing to decompress.
            self.position += u64::from(header.compressed_size);
            self.page_crc = None;
            return Ok(Paged::Skipped);
        }
        self.page_body = if compressed {
            PageBody::Compressed {
                size: header.compressed_size,
            }
        } else {
            PageBody::Stored
        };
        Ok(Paged::Started)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thrift::test_support::{Value, encoded};

    fn v2_page_header(
        value_count: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        is_compressed: bool,
        crc: Option<u32>,
    ) -> Vec<u8> {
        let data_v2 = vec![
            (1, Value::I32(value_count)),
            (2, Value::I32(0)),
            (3, Value::I32(value_count)),
            (4, Value::I32(0)), // PLAIN
            (5, Value::I32(0)),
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
            page_offset: 0,
            page_body_offset: 0,
            value_count_left: value_count,
            page_value_count: 0,
            page_value_count_left: 0,
            value_size: 4,
            page_crc: None,
            page_body: PageBody::Stored,
            codec,
            verify_checksums: true,
            limits: Limits::new(),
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
            (progress.row_count(), progress.stopped()),
            (4, Stopped::Done)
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
            row_count: u32::MAX - 1,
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
        assert_eq!(reader.page_crc, None);

        let mut batch2 = [0_u8; 8];
        let mut output2 = ColumnOutput::new(&mut batch2);
        let p2 = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output2, 2)
            .unwrap();
        assert_eq!((p2.row_count(), p2.stopped()), (2, Stopped::Done));
        assert_eq!(&batch2, &plain[8..]);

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

    fn header_plus(header_len: u64, extra: usize) -> usize {
        usize::try_from(header_len).unwrap() + extra
    }
}
