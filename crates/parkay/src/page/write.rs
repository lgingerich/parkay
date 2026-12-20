//! Page body framing, compression, CRC-32 checksumming, and header emission for
//! writing V1 data pages, V2 data pages, and dictionary pages.

use crate::errors::WriteError;
use crate::limits::Limits;
use crate::types::Encoding;

use super::codec::{Compression, Compressors};
use super::header::{DataPage, DataPageV2, DictionaryPage, PageHeader, PageKind};
use super::wire::page_header_encode;

/// Wire accounting returned after emitting one complete page (`[PageHeader][body]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WrittenPageMeta {
    /// Serialized `PageHeader` length in bytes.
    #[cfg(test)]
    pub(crate) header_len: u32,
    /// Uncompressed page body size (excluding `PageHeader`).
    #[cfg(test)]
    pub(crate) uncompressed_body_len: u32,
    /// Compressed/stored page body size (excluding `PageHeader`).
    #[cfg(test)]
    pub(crate) compressed_body_len: u32,
    /// Total serialized page size (`header_len + compressed_body_len`, verified `<= i32::MAX`).
    pub(crate) total_compressed_bytes: u32,
    /// Total uncompressed page size (`header_len + uncompressed_body_len`).
    pub(crate) total_uncompressed_bytes: u64,
}

/// Validates that `uncompressed_size` fits within `limits.page_size_max()` and `i32::MAX`.
fn check_uncompressed_page_size(size: usize, limits: &Limits) -> Result<u32, WriteError> {
    let limit = u64::from(limits.page_size_max()).min(i32::MAX as u64);
    let size_u64 = size as u64;
    if size_u64 > limit {
        return Err(WriteError::PageTooLarge {
            size: size_u64,
            limit,
        });
    }
    Ok(size as u32)
}

/// Validates that `compressed_size` and `header_size + compressed_size` both fit in
/// `i32::MAX` (required by `PageHeader.compressed_page_size` and
/// `OffsetIndex::PageLocation.compressed_page_size`).
fn check_compressed_page_size(
    header_size: usize,
    compressed_size: usize,
) -> Result<(u32, u32, u32), WriteError> {
    let max_i32 = i32::MAX as u64;
    let total = (header_size as u64).saturating_add(compressed_size as u64);
    if total > max_i32 {
        return Err(WriteError::PageTooLarge {
            size: total,
            limit: max_i32,
        });
    }
    Ok((header_size as u32, compressed_size as u32, total as u32))
}

/// Emits one `DICTIONARY_PAGE` into `out`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal page framing helper passing explicit wire fields"
)]
pub(crate) fn write_dictionary_page(
    values: &[u8],
    value_count: u32,
    encoding: Encoding,
    compression: Compression,
    write_checksum: bool,
    limits: &Limits,
    compressors: &mut Compressors,
    out: &mut Vec<u8>,
) -> Result<WrittenPageMeta, WriteError> {
    let uncompressed_body_size = check_uncompressed_page_size(values.len(), limits)?;
    let (stored_len, used_scratch) = if compression == Compression::Uncompressed {
        (values.len(), false)
    } else {
        (
            compressors.compress_into_scratch(compression, values)?,
            true,
        )
    };
    let stored_body = if used_scratch {
        &compressors.compress_scratch[..stored_len]
    } else {
        values
    };
    let Ok(compressed_body_size) = i32::try_from(stored_body.len()) else {
        return Err(WriteError::PageTooLarge {
            size: stored_body.len() as u64,
            limit: i32::MAX as u64,
        });
    };
    let crc = write_checksum.then(|| crc32fast::hash(stored_body));
    let header = PageHeader {
        compressed_size: compressed_body_size.cast_unsigned(),
        uncompressed_size: uncompressed_body_size,
        crc,
        kind: PageKind::Dictionary(DictionaryPage {
            value_count,
            encoding,
        }),
    };
    let start = out.len();
    page_header_encode(&header, out);
    let header_len = out.len() - start;
    let (header_size, compressed_body_u32, total_compressed_size) =
        check_compressed_page_size(header_len, stored_body.len())?;
    out.extend_from_slice(stored_body);
    let _ = compressed_body_u32;
    Ok(WrittenPageMeta {
        #[cfg(test)]
        header_len: header_size,
        #[cfg(test)]
        uncompressed_body_len: uncompressed_body_size,
        #[cfg(test)]
        compressed_body_len: compressed_body_u32,
        total_compressed_bytes: total_compressed_size,
        total_uncompressed_bytes: u64::from(header_size) + u64::from(uncompressed_body_size),
    })
}

/// Stages a V1 uncompressed body (`[len][rep]? [len][def]? [values]`) into `scratch`.
fn stage_v1_body(
    scratch: &mut Vec<u8>,
    rep_levels: &[u8],
    def_levels: &[u8],
    values: &[u8],
    has_rep: bool,
    has_def: bool,
) -> Result<(), WriteError> {
    scratch.clear();
    if has_rep {
        let Ok(rep_len) = u32::try_from(rep_levels.len()) else {
            return Err(WriteError::PageTooLarge {
                size: rep_levels.len() as u64,
                limit: u64::from(u32::MAX),
            });
        };
        scratch.extend_from_slice(&rep_len.to_le_bytes());
        scratch.extend_from_slice(rep_levels);
    }
    if has_def {
        let Ok(def_len) = u32::try_from(def_levels.len()) else {
            return Err(WriteError::PageTooLarge {
                size: def_levels.len() as u64,
                limit: u64::from(u32::MAX),
            });
        };
        scratch.extend_from_slice(&def_len.to_le_bytes());
        scratch.extend_from_slice(def_levels);
    }
    scratch.extend_from_slice(values);
    Ok(())
}

/// Emits one V1 `DATA_PAGE` into `out`.
///
/// `rep_levels` and `def_levels` are raw RLE payloads (without their V1 4-byte LE length
/// prefixes); when `has_rep` / `has_def` is `true`, this function prepends the 4-byte LE
/// length prefix before compressing the whole V1 body.
#[expect(
    clippy::too_many_arguments,
    reason = "internal page framing helper passing explicit wire fields"
)]
pub(crate) fn write_v1_data_page(
    rep_levels: &[u8],
    def_levels: &[u8],
    values: &[u8],
    value_count: u32,
    encoding: Encoding,
    has_rep: bool,
    has_def: bool,
    compression: Compression,
    write_checksum: bool,
    limits: &Limits,
    compressors: &mut Compressors,
    out: &mut Vec<u8>,
) -> Result<WrittenPageMeta, WriteError> {
    let uncompressed_len = (if has_rep { 4 + rep_levels.len() } else { 0 })
        .saturating_add(if has_def { 4 + def_levels.len() } else { 0 })
        .saturating_add(values.len());
    let uncompressed_body_size = check_uncompressed_page_size(uncompressed_len, limits)?;

    // Fast path: uncompressed page with no levels writes straight to `out` without copying
    // through `page_scratch`.
    let direct_uncompressed = compression == Compression::Uncompressed && !has_rep && !has_def;
    let (header_len, stored_len) = if direct_uncompressed {
        let crc = write_checksum.then(|| crc32fast::hash(values));
        let header = PageHeader {
            compressed_size: uncompressed_body_size,
            uncompressed_size: uncompressed_body_size,
            crc,
            kind: PageKind::Data(DataPage {
                value_count,
                encoding,
                definition_level_encoding: Encoding::Rle,
                repetition_level_encoding: Encoding::Rle,
            }),
        };
        let start = out.len();
        page_header_encode(&header, out);
        let hlen = out.len() - start;
        let _ = check_compressed_page_size(hlen, values.len())?;
        out.extend_from_slice(values);
        (hlen, values.len())
    } else {
        stage_v1_body(
            &mut compressors.page_scratch,
            rep_levels,
            def_levels,
            values,
            has_rep,
            has_def,
        )?;
        debug_assert_eq!(compressors.page_scratch.len(), uncompressed_len);

        let stored_is_compress_scratch = compression != Compression::Uncompressed;
        let stored_len = if stored_is_compress_scratch {
            let raw = std::mem::take(&mut compressors.page_scratch);
            let res = compressors.compress_into_scratch(compression, &raw);
            compressors.page_scratch = raw;
            res?
        } else {
            compressors.page_scratch.len()
        };
        let stored_body = if stored_is_compress_scratch {
            &compressors.compress_scratch[..stored_len]
        } else {
            &compressors.page_scratch[..stored_len]
        };
        let Ok(compressed_i32) = i32::try_from(stored_body.len()) else {
            return Err(WriteError::PageTooLarge {
                size: stored_body.len() as u64,
                limit: i32::MAX as u64,
            });
        };
        let crc = write_checksum.then(|| crc32fast::hash(stored_body));
        let header = PageHeader {
            compressed_size: compressed_i32.cast_unsigned(),
            uncompressed_size: uncompressed_body_size,
            crc,
            kind: PageKind::Data(DataPage {
                value_count,
                encoding,
                definition_level_encoding: Encoding::Rle,
                repetition_level_encoding: Encoding::Rle,
            }),
        };
        let start = out.len();
        page_header_encode(&header, out);
        let hlen = out.len() - start;
        let _ = check_compressed_page_size(hlen, stored_body.len())?;
        out.extend_from_slice(stored_body);
        (hlen, stored_body.len())
    };

    let (header_size, compressed_body_size, total_compressed_size) =
        check_compressed_page_size(header_len, stored_len)?;
    let _ = compressed_body_size;
    Ok(WrittenPageMeta {
        #[cfg(test)]
        header_len: header_size,
        #[cfg(test)]
        uncompressed_body_len: uncompressed_body_size,
        #[cfg(test)]
        compressed_body_len: compressed_body_size,
        total_compressed_bytes: total_compressed_size,
        total_uncompressed_bytes: u64::from(header_size) + u64::from(uncompressed_body_size),
    })
}

/// Minimum V2 values byte length worth compressing (below this, emit `is_compressed = false`).
const V2_COMPRESS_MIN_BYTES: usize = 64;
/// Minimum V2 values byte length that counts toward the incompressible circuit breaker.
const V2_BACKOFF_PAGE_MIN_BYTES: usize = 16 * 1024;

/// Adaptive V2 incompressible-page circuit breaker.
///
/// After 2 consecutive unshrunk pages (`values.len() >= 16 KiB` where compressed size
/// `>= 99%` of uncompressed), skips calling the compressor for `4 -> 8 -> 16 -> 32` pages
/// before re-probing 1 page, resetting to `0` if any probe shrinks.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct V2CompressionBackoff {
    consecutive_unshrunk: u8,
    backoff_limit: u8,
    skip_remaining: u8,
}

impl V2CompressionBackoff {
    /// Resets circuit-breaker state for a new column chunk.
    pub(crate) fn reset(&mut self) {
        self.consecutive_unshrunk = 0;
        self.backoff_limit = 0;
        self.skip_remaining = 0;
    }

    fn should_try_compress(&mut self, values_len: usize) -> bool {
        if values_len < V2_COMPRESS_MIN_BYTES {
            return false;
        }
        if self.skip_remaining > 0 {
            self.skip_remaining -= 1;
            return false;
        }
        true
    }

    fn record_outcome(&mut self, values_len: usize, shrunk: bool) {
        if shrunk {
            self.reset();
        } else if values_len >= V2_BACKOFF_PAGE_MIN_BYTES {
            self.consecutive_unshrunk = self.consecutive_unshrunk.saturating_add(1);
            if self.consecutive_unshrunk >= 2 {
                self.backoff_limit = match self.backoff_limit {
                    0 => 4,
                    4 => 8,
                    8 => 16,
                    _ => 32,
                };
                self.skip_remaining = self.backoff_limit;
            }
        }
    }
}

/// Emits one V2 `DATA_PAGE_V2` into `out`.
///
/// Levels (`rep_levels`, `def_levels`) remain uncompressed at the front of the body;
/// only `values` are compressed when `compression != Compression::Uncompressed`,
/// `values.len() >= 64`, not in incompressible backoff, and compression shrinks the buffer
/// below 99% of its uncompressed size.
#[expect(
    clippy::too_many_arguments,
    reason = "internal page framing helper passing explicit wire fields"
)]
pub(crate) fn write_v2_data_page(
    rep_levels: &[u8],
    def_levels: &[u8],
    values: &[u8],
    value_count: u32,
    null_count: u32,
    row_count: u32,
    encoding: Encoding,
    compression: Compression,
    write_checksum: bool,
    limits: &Limits,
    compressors: &mut Compressors,
    backoff: Option<&mut V2CompressionBackoff>,
    out: &mut Vec<u8>,
) -> Result<WrittenPageMeta, WriteError> {
    let levels_len = rep_levels.len().saturating_add(def_levels.len());
    let uncompressed_len = levels_len.saturating_add(values.len());
    let uncompressed_body_size = check_uncompressed_page_size(uncompressed_len, limits)?;
    let rep_size = rep_levels.len() as u32;
    let def_size = def_levels.len() as u32;

    // When `values` is empty/tiny, codec is `Uncompressed`, backoff is active, or
    // compression fails to shrink below 99%, store uncompressed (`is_compressed = false`).
    let mut backoff = backoff;
    let try_compress = compression != Compression::Uncompressed
        && !values.is_empty()
        && backoff
            .as_deref_mut()
            .map_or(values.len() >= V2_COMPRESS_MIN_BYTES, |b| {
                b.should_try_compress(values.len())
            });
    let (is_compressed, stored_values_len) = if try_compress {
        let compressed_len = compressors.compress_into_scratch(compression, values)?;
        let shrunk = compressed_len.saturating_mul(100) < values.len().saturating_mul(99);
        if let Some(b) = backoff {
            b.record_outcome(values.len(), shrunk);
        }
        if shrunk {
            (true, compressed_len)
        } else {
            (false, values.len())
        }
    } else {
        (false, values.len())
    };
    let stored_values = if is_compressed {
        &compressors.compress_scratch[..stored_values_len]
    } else {
        values
    };
    let compressed_body_len = levels_len.saturating_add(stored_values.len());
    let Ok(compressed_i32) = i32::try_from(compressed_body_len) else {
        return Err(WriteError::PageTooLarge {
            size: compressed_body_len as u64,
            limit: i32::MAX as u64,
        });
    };
    let crc = if write_checksum {
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(rep_levels);
        hasher.update(def_levels);
        hasher.update(stored_values);
        Some(hasher.finalize())
    } else {
        None
    };
    let header = PageHeader {
        compressed_size: compressed_i32.cast_unsigned(),
        uncompressed_size: uncompressed_body_size,
        crc,
        kind: PageKind::DataV2(DataPageV2 {
            value_count,
            null_count,
            row_count,
            encoding,
            definition_levels_size: def_size,
            repetition_levels_size: rep_size,
            is_compressed,
        }),
    };
    let start = out.len();
    page_header_encode(&header, out);
    let header_len = out.len() - start;
    let (header_size, compressed_body_size, total_compressed_size) =
        check_compressed_page_size(header_len, compressed_body_len)?;
    out.extend_from_slice(rep_levels);
    out.extend_from_slice(def_levels);
    out.extend_from_slice(stored_values);
    let _ = compressed_body_size;
    Ok(WrittenPageMeta {
        #[cfg(test)]
        header_len: header_size,
        #[cfg(test)]
        uncompressed_body_len: uncompressed_body_size,
        #[cfg(test)]
        compressed_body_len: compressed_body_size,
        total_compressed_bytes: total_compressed_size,
        total_uncompressed_bytes: u64::from(header_size) + u64::from(uncompressed_body_size),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::page_frame;

    #[test]
    fn v1_v2_and_dict_pages_roundtrip_through_page_frame() {
        let limits = Limits::new();
        let mut compressors = Compressors::new();
        let mut out = Vec::new();
        let values = [1_u8, 2, 3, 4, 5, 6, 7, 8];

        let meta = write_dictionary_page(
            &values,
            2,
            Encoding::Plain,
            Compression::Uncompressed,
            true,
            &limits,
            &mut compressors,
            &mut out,
        )
        .unwrap();
        let frame = page_frame(&out, out.len() as u64, &limits)
            .unwrap()
            .unwrap();
        assert_eq!(frame.header_size, meta.header_len);
        assert_eq!(frame.header.compressed_size, meta.compressed_body_len);
        assert_eq!(frame.header.uncompressed_size, meta.uncompressed_body_len);
        assert!(frame.header.crc.is_some());

        out.clear();
        let v1_meta = write_v1_data_page(
            &[],
            &[2, 1],
            &values,
            2,
            Encoding::Plain,
            false,
            true,
            Compression::Snappy,
            true,
            &limits,
            &mut compressors,
            &mut out,
        )
        .unwrap();
        let v1_frame = page_frame(&out, out.len() as u64, &limits)
            .unwrap()
            .unwrap();
        assert_eq!(v1_frame.header_size, v1_meta.header_len);
        assert_eq!(v1_frame.header.compressed_size, v1_meta.compressed_body_len);

        out.clear();
        let v2_meta = write_v2_data_page(
            &[],
            &[2, 0],
            &[],
            2,
            2,
            2,
            Encoding::Plain,
            Compression::Zstd(super::super::codec::ZstdLevel::DEFAULT),
            true,
            &limits,
            &mut compressors,
            None,
            &mut out,
        )
        .unwrap();
        let v2_frame = page_frame(&out, out.len() as u64, &limits)
            .unwrap()
            .unwrap();
        assert_eq!(v2_frame.header_size, v2_meta.header_len);
        assert_eq!(
            v2_frame.header.kind,
            PageKind::DataV2(DataPageV2 {
                value_count: 2,
                null_count: 2,
                row_count: 2,
                encoding: Encoding::Plain,
                definition_levels_size: 2,
                repetition_levels_size: 0,
                is_compressed: false,
            })
        );
    }

    #[test]
    fn v2_compression_backoff_skips_incompressible_and_resets_on_shrink() {
        let mut backoff = V2CompressionBackoff::default();
        assert!(!backoff.should_try_compress(32));
        // 2 consecutive unshrunk >= 16 KiB pages trigger 4-page backoff.
        assert!(backoff.should_try_compress(16 * 1024));
        backoff.record_outcome(16 * 1024, false);
        assert!(backoff.should_try_compress(16 * 1024));
        backoff.record_outcome(16 * 1024, false);
        for _ in 0..4 {
            assert!(!backoff.should_try_compress(16 * 1024));
        }
        // Probe page 5 tries again; if unshrunk, backs off for 8 pages.
        assert!(backoff.should_try_compress(16 * 1024));
        backoff.record_outcome(16 * 1024, false);
        for _ in 0..8 {
            assert!(!backoff.should_try_compress(16 * 1024));
        }
        // Probe succeeds -> resets backoff completely.
        assert!(backoff.should_try_compress(16 * 1024));
        backoff.record_outcome(16 * 1024, true);
        assert!(backoff.should_try_compress(16 * 1024));
    }
}
