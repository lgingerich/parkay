//! Sans-I/O page framing: header decoding, V1/V2 body framing, CRC-32 checks, and codecs.
//!
//! - `header.rs`: parsed page header types (`PageHeader`, `PageKind`, V1/V2/dictionary).
//! - `wire.rs`: Thrift compact-protocol `PageHeader` decoder built on `crate::thrift`.
//! - `body.rs`: V1/V2 body framing, CRC-32 verification, and section decompression.
//! - `codec.rs`: [`Codecs`], the unified reusable decompressor interface.
//!
//! Page error types live in [`crate::errors`] (re-exported below).

pub(crate) mod body;
mod codec;
pub(crate) mod header;
mod wire;

pub(crate) use body::{
    LevelsEncoding, PageLayout, V1Levels, V1LevelsFormat, V2LevelsSizes, decompress_section,
    ensure_scratch, frame_v1_body, frame_v2_body, verify_checksum,
};
pub(crate) use codec::Codec;
pub use codec::Codecs;
#[cfg(feature = "internals")]
pub use header::{DataPage, DataPageV2, DictionaryPage, PageHeader, PageKind};
#[cfg(feature = "internals")]
pub use wire::page_header_decode;

#[cfg(not(feature = "internals"))]
use self::header::PageHeader;
#[cfg(not(feature = "internals"))]
use self::wire::page_header_decode;
pub use crate::errors::PageError;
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
        Err(PageError::Thrift(ThriftError::SizeExceedsInput { offset, size, .. }))
            if u64::from(offset) + u64::from(size) > chunk_size_left =>
        {
            return Err(PageError::HeaderTruncated);
        }
        // Both are what a header cut short looks like: the input ends inside a value, or
        // a length runs past the end of the input.
        Err(PageError::Thrift(
            ThriftError::UnexpectedEof { .. } | ThriftError::SizeExceedsInput { .. },
        )) if !whole_chunk_given => return Ok(None),
        Err(PageError::Thrift(
            ThriftError::UnexpectedEof { .. } | ThriftError::SizeExceedsInput { .. },
        )) => {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_frame_rejects_oversized_field_length_as_truncated_header() {
        // Thrift compact struct with an unknown binary field (id 15, type BINARY = 8)
        // claiming 100 bytes, followed by only 2 bytes in `input`.
        let header = [0xF8_u8, 100, 0xAA, 0xBB];
        let limits = Limits::default();
        // When `chunk_size_left` cannot possibly hold the 100-byte binary, reject right
        // away rather than asking for more bytes.
        assert_eq!(
            page_frame(&header, 20, &limits),
            Err(PageError::HeaderTruncated)
        );
        // When the whole chunk is already given, also return `HeaderTruncated`.
        assert_eq!(
            page_frame(&header, header.len() as u64, &limits),
            Err(PageError::HeaderTruncated)
        );
        // When the remaining chunk is large enough to hold the binary, ask for more.
        assert_eq!(page_frame(&header, 200, &limits), Ok(None));
    }
}
