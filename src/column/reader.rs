//! [`ColumnReader`]: decoding one column chunk into the caller's buffers.

use super::chunk::Chunk;
use super::errors::{ReadError, Unsupported};
use super::output::{ChunkBytes, ColumnOutput, Progress, Stopped};
use crate::limits::Limits;
use crate::metadata::Encoding;
use crate::page::header::PageKind;
use crate::page::{Codec, Codecs, PageError, page_frame};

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
    /// Values of the chunk in pages not yet started.
    value_count_left: u64,
    /// Values in the current page.
    page_value_count: u32,
    /// Values of the current page not yet read or skipped.
    page_value_count_left: u32,
    /// Bytes one value takes, in a page and in the output.
    value_size: u32,
    /// Where the current page's values are.
    page_body: PageBody,
    /// How the chunk's pages are compressed.
    codec: Codec,
    /// The limit a page's decompressed size is checked against.
    limits: Limits,
    /// A decompressed page. Kept at the size of the largest page so far, so that only a
    /// larger page writes zeros to make room.
    scratch: Vec<u8>,
}

impl ColumnReader {
    /// A reader with no chunk begun. Reading from it finds the end of a chunk at once.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts reading `chunk`, dropping whatever was left of the chunk before it.
    pub fn begin(&mut self, chunk: &Chunk, limits: &Limits) {
        let range = chunk.byte_range();
        self.position = range.start;
        self.chunk_end = range.end;
        self.page_offset = range.start;
        self.value_count_left = chunk.value_count();
        self.page_value_count = 0;
        self.page_value_count_left = 0;
        self.value_size = chunk.value_size();
        self.page_body = PageBody::Stored;
        self.codec = chunk.codec();
        self.limits = *limits;
    }

    /// Decodes up to `row_count` rows into `output`, after the rows already in it,
    /// crossing from page to page as needed.
    ///
    /// `bytes` must hold the same bytes of the file on every call for one chunk. The
    /// call stops early, and says why, at the end of the chunk or when `bytes` does not
    /// hold what comes next; the rows it wrote stay written.
    ///
    /// A compressed page that the rest of the batch has room for is decompressed
    /// straight into `output`. Any other is decompressed into the reader's scratch and
    /// copied out as it is asked for.
    ///
    /// # Errors
    ///
    /// Returns an error if `output` cannot hold the rows asked for, in which case
    /// nothing is read, or if a page is malformed or uses something Parkay does not read
    /// yet. After a page error the chunk cannot be read further. The rows `output`
    /// counts are as they were before the call, and the bytes of the buffer past them
    /// may have been written to.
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
                    let input = bytes.from(self.position);
                    let size = wanted as usize * value_size;
                    // PLAIN fixed-width values are already in the output's layout. Check
                    // for the whole slice first so normal reads avoid a runtime division.
                    if let Some(src) = input.get(..size) {
                        let (dest, rest) = out.split_at_mut(size);
                        dest.copy_from_slice(src);
                        out = rest;
                        self.position += size as u64;
                        wanted
                    } else {
                        let held = u32::try_from(input.len() / value_size).unwrap_or(u32::MAX);
                        if held == 0 {
                            break Stopped::MissingBytes {
                                start: self.position,
                                end: self.position
                                    + u64::from(self.page_value_count_left)
                                        * u64::from(self.value_size),
                            };
                        }
                        debug_assert!(held < wanted);
                        let partial_size = held as usize * value_size;
                        let (dest, rest) = out.split_at_mut(partial_size);
                        dest.copy_from_slice(&input[..partial_size]);
                        out = rest;
                        self.position += partial_size as u64;
                        held
                    }
                }
                PageBody::Compressed { size } => {
                    // `wanted` is the whole page only when none of it has been read or
                    // skipped and the batch has room for all of it. The decompressed
                    // page is then exactly the bytes the output wants, so it is
                    // decompressed straight there.
                    // Note: measured, not assumed. Against always going through the
                    // scratch, this is 2% faster on values Snappy shrinks and 2.5 times
                    // faster on values it cannot, where decompressing is nearly a copy
                    // (`docs/perf/column-read.md`).
                    let whole_page = wanted == self.page_value_count;
                    if self
                        .read_compressed(bytes, codecs, out, size, whole_page)?
                        .is_none()
                    {
                        break Stopped::MissingBytes {
                            start: self.position,
                            end: self.position + u64::from(size),
                        };
                    }
                    if whole_page {
                        let page_size = self.page_value_count as usize * value_size;
                        out = &mut out[page_size..];
                        wanted
                    } else {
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

    /// Decompresses the current page's body straight into `out` (when `whole_page`) or
    /// into `self.scratch`. Returns `None` if `bytes` does not hold all `size` bytes yet.
    fn read_compressed(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        out: &mut [u8],
        size: u32,
        whole_page: bool,
    ) -> Result<Option<()>, ReadError> {
        let Some(body) = bytes.from(self.position).get(..size as usize) else {
            return Ok(None);
        };
        let page_size = self.page_value_count as usize * self.value_size as usize;
        let target = if whole_page {
            &mut out[..page_size]
        } else {
            if self.scratch.len() < page_size {
                self.scratch.resize(page_size, 0);
            }
            &mut self.scratch[..page_size]
        };
        let offset = self.page_offset;
        codecs
            .decompress(self.codec, body, target)
            .map_err(|source| ReadError::Page { offset, source })?;
        self.position += u64::from(size);
        if !whole_page {
            self.page_body = PageBody::Scratch;
        }
        Ok(Some(()))
    }

    /// Passes over up to `row_count` rows without decoding them.
    ///
    /// Only page headers are read, so `bytes` need not hold the values skipped, and a
    /// compressed page that is skipped whole is never decompressed. The call stops
    /// early, and says why, at the end of the chunk or when `bytes` does not hold the
    /// next page header.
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
        self.value_count_left -= u64::from(value_count);
        self.page_value_count = value_count;
        self.page_value_count_left = value_count;
        if value_count == 0 {
            // Nothing to read, and for a compressed page nothing to decompress.
            self.position += u64::from(header.compressed_size);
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
        encoded(&Value::Struct(vec![
            (1, Value::I32(3)), // DATA_PAGE_V2
            (2, Value::I32(uncompressed_size)),
            (3, Value::I32(compressed_size)),
            (8, Value::Struct(data_v2)),
        ]))
    }

    fn reader_for_raw_chunk(chunk_len: usize, value_count: u64, codec: Codec) -> ColumnReader {
        ColumnReader {
            position: 0,
            chunk_end: chunk_len as u64,
            page_offset: 0,
            value_count_left: value_count,
            page_value_count: 0,
            page_value_count_left: 0,
            value_size: 4,
            page_body: PageBody::Stored,
            codec,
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
        let mut chunk = v2_page_header(4, 16, 16, false);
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
        let mut chunk = v2_page_header(4, 16, 12, false);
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
        let mut chunk = v2_page_header(0, 0, 1, true);
        chunk.push(0xFF);
        chunk.extend_from_slice(&v2_page_header(2, 8, 8, false));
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
}
