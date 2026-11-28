//! Page framing: finding the pages of a column chunk in its bytes.
//!
//! A column chunk is a run of pages, each a Thrift header followed by the page's
//! bytes. A header has no length prefix, so the next page is found only by decoding the
//! header in front of it. This module does that for one page at a time and checks what
//! the header claims before anything acts on it. It performs no I/O.
//!
//! # How to read this module
//!
//! - `header.rs`: what a page header says, as plain values.
//! - `wire/`: the decoder from Thrift bytes to those values, built on `crate::thrift`
//!   the way `metadata/wire/` is.
//! - `codec.rs`: [`Codecs`], the one interface over the decompressors.
//! - `errors.rs`: [`PageError`].
//!
//! The design is in `docs/subsystems/columns.md`.

mod codec;
mod errors;
pub(crate) mod header;
mod wire;

pub(crate) use codec::Codec;
pub use codec::Codecs;
pub use errors::{PageError, PageStructure};
#[cfg(feature = "internals")]
pub use header::{DataPage, DataPageV2, DictionaryPage, PageHeader, PageKind};
#[cfg(feature = "internals")]
pub use wire::page_header::page_header_decode;

#[cfg(not(feature = "internals"))]
use self::header::PageHeader;
#[cfg(not(feature = "internals"))]
use self::wire::page_header::page_header_decode;
use crate::limits::Limits;
use crate::thrift::ThriftError;

/// A page found at the start of some bytes: its header, and where its own bytes begin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    /// The page's header.
    pub header: PageHeader,
    /// Bytes the header takes. The page's own bytes follow.
    pub header_size: u32,
}

/// Checks a page's stored bytes against the IEEE CRC-32 checksum recorded in its header.
///
/// # Errors
///
/// Returns [`PageError::Checksum`] if the computed CRC-32 differs from `expected`.
pub(crate) fn verify_checksum(body: &[u8], expected: u32) -> Result<(), PageError> {
    // `crc32fast::hash` takes a plain byte slice and handles any length and alignment
    // internally, so no caller-side length or alignment guard is needed.
    let found = crc32fast::hash(body);
    if found != expected {
        return Err(PageError::Checksum { expected, found });
    }
    Ok(())
}

/// Finds the page whose header starts `input`.
///
/// `input` is whatever the caller has of the column chunk from the header on, and
/// `chunk_size_left` is how many bytes the chunk has from the header to its end.
/// Returns `None` when `input` ends inside the header and the chunk has more bytes than
/// were given, so that more can be fetched.
///
/// # Errors
///
/// Returns an error if the header is malformed, if the chunk ends inside it, or if the
/// page it describes runs past the end of the chunk or exceeds
/// [`Limits::page_size_max`].
pub fn page_frame(
    input: &[u8],
    chunk_size_left: u64,
    limits: &Limits,
) -> Result<Option<Frame>, PageError> {
    // A header never extends past its chunk, so bytes beyond the chunk are not offered
    // to the decoder.
    let within = usize::try_from(chunk_size_left).map_or(input.len(), |left| left.min(input.len()));
    let input = &input[..within];
    let whole_chunk_given = input.len() as u64 >= chunk_size_left;
    let (header, header_size) = match page_header_decode(input) {
        Ok(decoded) => decoded,
        // Both are what a header cut short looks like: the input ends inside a value, or
        // a length runs past the end of the input.
        Err(PageError::Thrift(
            ThriftError::UnexpectedEof { .. } | ThriftError::SizeExceedsInput { .. },
        )) if !whole_chunk_given => return Ok(None),
        Err(PageError::Thrift(ThriftError::UnexpectedEof { .. })) => {
            return Err(PageError::HeaderTruncated);
        }
        Err(error) => return Err(error),
    };
    debug_assert!(u64::from(header_size) <= chunk_size_left);
    let body_size_left = chunk_size_left - u64::from(header_size);
    if u64::from(header.compressed_size) > body_size_left {
        return Err(PageError::PastChunkEnd {
            size: header.compressed_size,
        });
    }
    let limit = limits.page_size_max();
    if header.uncompressed_size > limit {
        return Err(PageError::PageTooLarge {
            size: header.uncompressed_size,
            limit,
        });
    }
    Ok(Some(Frame {
        header,
        header_size,
    }))
}
