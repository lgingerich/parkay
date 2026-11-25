//! [`ColumnReader`]: decoding one column chunk into the caller's buffers.

use super::chunk::Chunk;
use super::errors::{ReadError, Unsupported};
use super::output::{ChunkBytes, ColumnOutput, Progress, Stopped};
use crate::limits::Limits;
use crate::metadata::Encoding;
use crate::page::header::PageKind;
use crate::page::{PageError, page_frame};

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

/// Reads one column, chunk after chunk, into buffers the caller owns.
///
/// Keep one per column and reuse it across column chunks and files: call
/// [`begin`](Self::begin) for each chunk, then [`read`](Self::read) or
/// [`skip`](Self::skip) until the chunk ends. A reader holds positions and counts, and
/// no reference to the chunk's bytes, so the same bytes are passed to every call.
///
/// A reader performs no I/O, starts no threads, and shares nothing: each call runs to
/// its end on the thread that made it.
#[derive(Debug, Default)]
pub struct ColumnReader {
    /// Offset in the file of the next byte not yet consumed: a page header when
    /// `page_value_count_left` is zero, and a value of the current page otherwise.
    position: u64,
    /// Offset in the file of the byte after the chunk's last.
    chunk_end: u64,
    /// Values of the chunk in pages not yet started.
    value_count_left: u64,
    /// Values of the current page not yet read or skipped.
    page_value_count_left: u32,
    /// Bytes one value takes, in a page and in the output.
    value_size: u32,
    /// The limit a page's decompressed size is checked against.
    limits: Limits,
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
        self.value_count_left = chunk.value_count();
        self.page_value_count_left = 0;
        self.value_size = chunk.value_size();
        self.limits = *limits;
    }

    /// Decodes up to `row_count` rows into `output`, after the rows already in it,
    /// crossing from page to page as needed.
    ///
    /// `bytes` must hold the same bytes of the file on every call for one chunk. The
    /// call stops early, and says why, at the end of the chunk or when `bytes` does not
    /// hold what comes next; the rows it wrote stay written.
    ///
    /// # Errors
    ///
    /// Returns an error if `output` cannot hold the rows asked for, in which case
    /// nothing is read, or if a page is malformed or uses something Parkay does not read
    /// yet. After a page error the chunk cannot be read further.
    pub fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        output: &mut ColumnOutput<'_>,
        row_count: u32,
    ) -> Result<Progress, ReadError> {
        let value_size = self.value_size as usize;
        let needed =
            (u64::from(output.row_count) + u64::from(row_count)) * u64::from(self.value_size);
        let found = output.values.len() as u64;
        if needed > found {
            return Err(ReadError::OutputTooSmall { needed, found });
        }
        let mut rows = 0_u32;
        // Bounded: every pass reads at least one row, consumes at least the byte of a
        // page header, or leaves the loop.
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
            let input = bytes.from(self.position);
            let wanted = (row_count - rows).min(self.page_value_count_left);
            let held = u32::try_from(input.len() / value_size).unwrap_or(u32::MAX);
            let count = wanted.min(held);
            if count == 0 {
                break Stopped::MissingBytes {
                    start: self.position,
                    end: self.position
                        + u64::from(self.page_value_count_left) * u64::from(self.value_size),
                };
            }
            let size = count as usize * value_size;
            let start = (output.row_count + rows) as usize * value_size;
            // PLAIN fixed-width values are already in the output's layout.
            output.values[start..start + size].copy_from_slice(&input[..size]);
            self.consume(count);
            rows += count;
        };
        output.row_count += rows;
        Ok(Progress {
            row_count: rows,
            stopped,
        })
    }

    /// Passes over up to `row_count` rows without decoding them.
    ///
    /// Only page headers are read, so `bytes` need not hold the values skipped. The
    /// call stops early, and says why, at the end of the chunk or when `bytes` does not
    /// hold the next page header.
    ///
    /// # Errors
    ///
    /// Returns an error if a page is malformed or uses something Parkay does not read
    /// yet. After a page error the chunk cannot be read further.
    pub fn skip(&mut self, bytes: ChunkBytes<'_>, row_count: u32) -> Result<Progress, ReadError> {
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
            self.consume(count);
            rows += count;
        };
        Ok(Progress {
            row_count: rows,
            stopped,
        })
    }

    /// Moves past `count` values of the current page.
    fn consume(&mut self, count: u32) {
        debug_assert!(count <= self.page_value_count_left);
        self.page_value_count_left -= count;
        self.position += u64::from(count) * u64::from(self.value_size);
        debug_assert!(self.position <= self.chunk_end);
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
        let (value_count, encoding) = match header.kind {
            PageKind::Index => {
                self.position += u64::from(frame.header_size) + u64::from(header.compressed_size);
                return Ok(Paged::Skipped);
            }
            PageKind::Dictionary(_) => return Err(unsupported(Unsupported::DictionaryPage)),
            PageKind::Data(page) => (page.value_count, page.encoding),
            PageKind::DataV2(page) => {
                // A required flat column has no levels and no nulls, and a row per value.
                let levels_size =
                    page.definition_levels_size != 0 || page.repetition_levels_size != 0;
                if levels_size || page.null_count != 0 || page.row_count != page.value_count {
                    return Err(page_error(PageError::LevelsInvalid));
                }
                (page.value_count, page.encoding)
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
        if header.compressed_size != header.uncompressed_size {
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
        let expected = u64::from(value_count) * u64::from(self.value_size);
        if expected != u64::from(header.compressed_size) {
            return Err(page_error(PageError::ValuesSize {
                values: value_count,
                expected,
                found: header.compressed_size,
            }));
        }
        self.position += u64::from(frame.header_size);
        self.value_count_left -= u64::from(value_count);
        self.page_value_count_left = value_count;
        if value_count == 0 {
            Ok(Paged::Skipped)
        } else {
            Ok(Paged::Started)
        }
    }
}
