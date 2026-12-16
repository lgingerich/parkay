//! Sans-I/O page framing: header decoding, V1/V2 body framing, CRC-32 checks, and codecs.
//!
//! - `header.rs`: parsed page header types (`PageHeader`, `PageKind`, V1/V2/dictionary).
//! - `wire.rs`: Thrift compact-protocol `PageHeader` decoder built on `crate::thrift`.
//! - `body.rs`: V1/V2 body framing, CRC-32 verification, and section decompression.
//! - `codec/`: [`Codecs`], the unified reusable decompressor interface.
//!
//! Page error types live in [`crate::errors`] (re-exported below).

pub(crate) mod body;
mod codec;
pub(crate) mod header;
mod wire;

pub(crate) use body::{
    LevelsEncoding, PageLayout, V1Levels, V1LevelsFormat, V2LevelsSizes, decompress_section,
    ensure_scratch_arc, frame_v1_body, frame_v2_body, verify_checksum,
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
#[cfg(feature = "encryption")]
use crate::crypto::{ColumnDecryptor, NONCE_SIZE, SIZE_PREFIX_LEN, TAG_SIZE};
use crate::errors::PageError;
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
/// Returns an error if the header is malformed, if the chunk ends inside it, if the
/// header exceeds [`Limits::page_header_size_max`], if the page it describes runs past
/// the end of the chunk or exceeds [`Limits::page_size_max`] /
/// [`Limits::compressed_page_size_max`], or if a V2 header fails chunk-independent
/// validation.
pub fn page_frame(
    input: &[u8],
    chunk_size_left: u64,
    limits: &Limits,
) -> Result<Option<Frame>, PageError> {
    let header_limit = limits.page_header_size_max();
    let header_limit_u64 = u64::from(header_limit);
    // A header never extends past its chunk or `page_header_size_max`, so bytes beyond
    // either bound are not offered to the decoder.
    let window_limit = chunk_size_left.min(header_limit_u64);
    let within = usize::try_from(window_limit).map_or(input.len(), |left| left.min(input.len()));
    let input = &input[..within];
    let hit_header_limit =
        chunk_size_left > header_limit_u64 && input.len() as u64 >= header_limit_u64;
    let whole_chunk_given = input.len() as u64 >= chunk_size_left;
    let (header, header_size) = match page_header_decode(input) {
        Ok(decoded) => decoded,
        Err(PageError::Thrift(ThriftError::SizeExceedsInput { offset, size, .. })) => {
            let needed = u64::from(offset) + u64::from(size);
            if needed > header_limit_u64 || hit_header_limit {
                return Err(PageError::HeaderTooLarge {
                    limit: header_limit,
                });
            }
            if needed > chunk_size_left || whole_chunk_given {
                return Err(PageError::HeaderTruncated);
            }
            return Ok(None);
        }
        Err(PageError::Thrift(ThriftError::UnexpectedEof { .. })) => {
            if hit_header_limit {
                return Err(PageError::HeaderTooLarge {
                    limit: header_limit,
                });
            }
            if whole_chunk_given {
                return Err(PageError::HeaderTruncated);
            }
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    debug_assert!(header_size <= header_limit);
    debug_assert!(u64::from(header_size) <= chunk_size_left);
    validate_frame_bounds(header, header_size, chunk_size_left, limits, 0)?;
    Ok(Some(Frame {
        header,
        header_size,
    }))
}

/// Finds and decrypts the encrypted page header starting `input` using `decryptor`.
///
/// Returns `Ok(None)` when `input` does not yet hold all bytes of the framed AES-GCM
/// header and the chunk has more bytes left.
#[cfg(feature = "encryption")]
#[expect(
    clippy::too_many_arguments,
    reason = "sans-I/O encrypted page framing borrows reusable caller scratch buffers"
)]
pub(crate) fn page_frame_encrypted(
    input: &[u8],
    chunk_size_left: u64,
    limits: &Limits,
    decryptor: &ColumnDecryptor,
    is_dictionary: bool,
    page_ordinal: i16,
    aad_buf: &mut Vec<u8>,
    header_buf: &mut Vec<u8>,
) -> Result<Option<Frame>, PageError> {
    let header_limit = limits.page_header_size_max();
    let header_limit_u64 = u64::from(header_limit);
    if input.len() < SIZE_PREFIX_LEN {
        if (input.len() as u64) >= chunk_size_left {
            return Err(PageError::HeaderTruncated);
        }
        return Ok(None);
    }
    let frame_len = u32::from_le_bytes([input[0], input[1], input[2], input[3]]);
    let min_frame = u32::try_from(NONCE_SIZE + TAG_SIZE).unwrap_or(u32::MAX);
    if frame_len < min_frame {
        return Err(PageError::HeaderTruncated);
    }
    let total_size = u64::from(SIZE_PREFIX_LEN as u32) + u64::from(frame_len);
    if total_size > header_limit_u64 {
        return Err(PageError::HeaderTooLarge {
            limit: header_limit,
        });
    }
    if total_size > chunk_size_left {
        return Err(PageError::HeaderTruncated);
    }
    if total_size > input.len() as u64 {
        return Ok(None);
    }
    let consumed =
        decryptor.decrypt_page_header(is_dictionary, page_ordinal, input, aad_buf, header_buf)?;
    let header_size = u32::try_from(consumed).map_err(|_err| PageError::HeaderTooLarge {
        limit: header_limit,
    })?;
    let (header, _plain_len) = page_header_decode(header_buf)?;
    validate_frame_bounds(
        header,
        header_size,
        chunk_size_left,
        limits,
        decryptor.body_overhead(),
    )?;
    Ok(Some(Frame {
        header,
        header_size,
    }))
}

fn validate_frame_bounds(
    header: PageHeader,
    header_size: u32,
    chunk_size_left: u64,
    limits: &Limits,
    crypto_overhead: u32,
) -> Result<(), PageError> {
    let body_size_left = chunk_size_left - u64::from(header_size);
    if u64::from(header.compressed_size) > body_size_left {
        return Err(PageError::PastChunkEnd {
            size: header.compressed_size,
        });
    }
    let page_limit = limits.page_size_max();
    if header.uncompressed_size > page_limit {
        return Err(PageError::PageTooLarge {
            size: u64::from(header.uncompressed_size),
            limit: page_limit,
        });
    }
    let compressed_limit = limits.compressed_page_size_max();
    if header.compressed_size > compressed_limit {
        return Err(PageError::CompressedPageTooLarge {
            size: header.compressed_size,
            limit: compressed_limit,
        });
    }
    header.validate_with_crypto_overhead(crypto_overhead)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thrift::test_support::{Value, encoded};

    struct V2Header {
        uncompressed_size: i32,
        compressed_size: i32,
        value_count: i32,
        null_count: i32,
        row_count: i32,
        def_levels_size: i32,
        rep_levels_size: i32,
        is_compressed: bool,
    }

    impl V2Header {
        fn encode(self) -> Vec<u8> {
            let v2 = Value::Struct(vec![
                (1, Value::I32(self.value_count)),
                (2, Value::I32(self.null_count)),
                (3, Value::I32(self.row_count)),
                (4, Value::I32(0)), // PLAIN
                (5, Value::I32(self.def_levels_size)),
                (6, Value::I32(self.rep_levels_size)),
                (7, Value::Bool(self.is_compressed)),
            ]);
            encoded(&Value::Struct(vec![
                (1, Value::I32(3)), // DATA_PAGE_V2
                (2, Value::I32(self.uncompressed_size)),
                (3, Value::I32(self.compressed_size)),
                (8, v2),
            ]))
        }
    }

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

    #[test]
    fn page_frame_enforces_page_header_size_max() {
        // Unknown binary field claiming 100 bytes: rejected immediately when
        // `page_header_size_max` is 50, even if the chunk has 200 bytes left.
        let oversized_field = [0xF8_u8, 100, 0xAA, 0xBB];
        let tight = Limits::new().with_page_header_size_max(50);
        assert_eq!(
            page_frame(&oversized_field, 200, &tight),
            Err(PageError::HeaderTooLarge { limit: 50 })
        );

        // Binary field whose `offset + size == header_limit` still exceeds
        // `page_header_size_max` once its length varint is counted. When the caller
        // supplied at least `header_limit` bytes (`hit_header_limit == true`), `page_frame`
        // must reject with `HeaderTooLarge` rather than returning `Ok(None)` forever.
        let mut boundary_field = vec![0_u8; 200];
        boundary_field[0] = 0x91; // field 9, BOOL_TRUE (1 byte)
        boundary_field[1] = 0x11; // field 10, BOOL_TRUE (1 byte)
        boundary_field[2] = 0x11; // field 11, BOOL_TRUE (1 byte)
        boundary_field[3] = 0x18; // field 12, BINARY (header at index 3, length varint at offset 4)
        boundary_field[4] = 46; // offset (4) + size (46) == 50, actual end == 51 > 50
        assert_eq!(
            page_frame(&boundary_field, 200, &tight),
            Err(PageError::HeaderTooLarge { limit: 50 })
        );

        // A valid V2 header whose encoded length exceeds `page_header_size_max`.
        let valid = V2Header {
            uncompressed_size: 16,
            compressed_size: 16,
            value_count: 4,
            null_count: 0,
            row_count: 4,
            def_levels_size: 0,
            rep_levels_size: 0,
            is_compressed: false,
        }
        .encode();
        let chunk_left = valid.len() as u64 + 16;
        let exact_limit = u32::try_from(valid.len()).unwrap();
        assert!(
            page_frame(
                &valid,
                chunk_left,
                &Limits::new().with_page_header_size_max(exact_limit)
            )
            .unwrap()
            .is_some()
        );
        let too_small = exact_limit - 1;
        assert_eq!(
            page_frame(
                &valid,
                chunk_left,
                &Limits::new().with_page_header_size_max(too_small)
            ),
            Err(PageError::HeaderTooLarge { limit: too_small })
        );
    }

    #[test]
    fn page_frame_enforces_compressed_page_size_max() {
        let limits = Limits::new().with_page_size_max(100);
        let compressed_limit = limits.compressed_page_size_max();
        assert_eq!(compressed_limit, 100 + 25 + 64);

        // At the compressed limit: accepted.
        let at_limit = V2Header {
            uncompressed_size: 100,
            compressed_size: i32::try_from(compressed_limit).unwrap(),
            value_count: 25,
            null_count: 0,
            row_count: 25,
            def_levels_size: 0,
            rep_levels_size: 0,
            is_compressed: true,
        }
        .encode();
        let chunk_left = at_limit.len() as u64 + u64::from(compressed_limit) + 10;
        assert!(
            page_frame(&at_limit, chunk_left, &limits)
                .unwrap()
                .is_some()
        );

        // One byte over the compressed limit: rejected.
        let over_limit = V2Header {
            uncompressed_size: 100,
            compressed_size: i32::try_from(compressed_limit + 1).unwrap(),
            value_count: 25,
            null_count: 0,
            row_count: 25,
            def_levels_size: 0,
            rep_levels_size: 0,
            is_compressed: true,
        }
        .encode();
        assert_eq!(
            page_frame(&over_limit, chunk_left, &limits),
            Err(PageError::CompressedPageTooLarge {
                size: compressed_limit + 1,
                limit: compressed_limit,
            })
        );
    }

    #[test]
    fn page_frame_validates_v2_header_invariants() {
        let limits = Limits::new();

        // Uncompressed V2 page with differing sizes -> SizesDiffer.
        let sizes_differ = V2Header {
            uncompressed_size: 16,
            compressed_size: 12,
            value_count: 4,
            null_count: 0,
            row_count: 4,
            def_levels_size: 0,
            rep_levels_size: 0,
            is_compressed: false,
        }
        .encode();
        assert_eq!(
            page_frame(&sizes_differ, 100, &limits),
            Err(PageError::SizesDiffer {
                compressed: 12,
                uncompressed: 16,
            })
        );

        // Level sizes exceeding compressed or uncompressed size (and u32 overflow).
        let levels_over_compressed = V2Header {
            uncompressed_size: 20,
            compressed_size: 10,
            value_count: 4,
            null_count: 0,
            row_count: 4,
            def_levels_size: 6,
            rep_levels_size: 5,
            is_compressed: true,
        }
        .encode();
        assert_eq!(
            page_frame(&levels_over_compressed, 100, &limits),
            Err(PageError::LevelsTruncated {
                needed: 11,
                found: 10,
            })
        );
        let levels_overflow = V2Header {
            uncompressed_size: 20,
            compressed_size: 20,
            value_count: 4,
            null_count: 0,
            row_count: 4,
            def_levels_size: i32::MAX,
            rep_levels_size: i32::MAX,
            is_compressed: false,
        }
        .encode();
        assert_eq!(
            page_frame(&levels_overflow, 100, &limits),
            Err(PageError::LevelsTruncated {
                needed: u64::from(i32::MAX.cast_unsigned()) * 2,
                found: 20,
            })
        );

        // Invalid counts: null_count > value_count, row_count > value_count,
        // and value_count > 0 with row_count == 0.
        for (value_count, null_count, row_count) in [(4, 5, 4), (4, 0, 5), (4, 0, 0)] {
            let bytes = V2Header {
                uncompressed_size: 16,
                compressed_size: 16,
                value_count,
                null_count,
                row_count,
                def_levels_size: 0,
                rep_levels_size: 0,
                is_compressed: false,
            }
            .encode();
            assert_eq!(
                page_frame(&bytes, 100, &limits),
                Err(PageError::InvalidCounts {
                    value_count: value_count.cast_unsigned(),
                    null_count: null_count.cast_unsigned(),
                    row_count: row_count.cast_unsigned(),
                }),
                "counts ({value_count}, {null_count}, {row_count})"
            );
        }

        // Empty V2 page (0 values, 0 nulls, 0 rows) is valid.
        let empty = V2Header {
            uncompressed_size: 0,
            compressed_size: 0,
            value_count: 0,
            null_count: 0,
            row_count: 0,
            def_levels_size: 0,
            rep_levels_size: 0,
            is_compressed: false,
        }
        .encode();
        assert!(page_frame(&empty, 100, &limits).unwrap().is_some());
    }
}
