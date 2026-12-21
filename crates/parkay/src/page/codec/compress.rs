//! Reusable page compression across all 8 Parquet codecs plus two shared scratch
//! buffers (`page_scratch` and `compress_scratch`).

use std::fmt;

use crate::errors::WriteError;
use crate::types::CompressionCodec;

/// Maximum input length accepted by `LZ4_compress_default` (`0x7E00_0000`, ~2.0 GiB),
/// preventing `c_int` length truncation in `lzzzz`.
#[cfg(feature = "lz4")]
const LZ4_MAX_INPUT_SIZE: usize = 0x7E00_0000;

/// Canonical 1-byte empty LZ4 raw block (`0x00` token).
#[cfg(feature = "lz4")]
const LZ4_EMPTY_BLOCK: [u8; 1] = [0x00];

/// Canonical 3-byte `LZO1X` EOF marker representing an empty block.
#[cfg(feature = "lzo")]
const LZO1X_EMPTY_BLOCK: [u8; 3] = [0x11, 0x00, 0x00];

/// Maximum number of distinct Gzip compression levels cached concurrently per
/// [`Compressors`] instance.
#[cfg(feature = "gzip")]
const GZIP_CACHE_SLOTS: usize = 4;

/// Validated Zstandard compression level (`-7..=22`, default `3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ZstdLevel(i32);

impl ZstdLevel {
    /// Minimum Zstandard level (`-7`).
    pub const MIN: i32 = -7;
    /// Default Zstandard level (`3`).
    pub const DEFAULT: Self = Self(3);
    /// Maximum Zstandard level (`22`).
    pub const MAX: i32 = 22;

    /// Validates a Zstandard compression level in `-7..=22`.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::InvalidOption`] if `level` is outside `-7..=22`.
    pub const fn new(level: i32) -> Result<Self, WriteError> {
        if level < Self::MIN || level > Self::MAX {
            return Err(WriteError::InvalidOption {
                detail: "Zstd compression level must be in -7..=22",
            });
        }
        Ok(Self(level))
    }

    /// The numeric compression level.
    #[must_use]
    pub const fn get(self) -> i32 {
        self.0
    }
}

impl Default for ZstdLevel {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Validated Gzip compression level (`1..=12`, default `6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GzipLevel(u32);

impl GzipLevel {
    /// Minimum Gzip level (`1`).
    pub const MIN: u32 = 1;
    /// Default Gzip level (`6`).
    pub const DEFAULT: Self = Self(6);
    /// Maximum Gzip level (`12`).
    pub const MAX: u32 = 12;

    /// Validates a Gzip compression level in `1..=12`.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::InvalidOption`] if `level` is outside `1..=12`.
    pub const fn new(level: u32) -> Result<Self, WriteError> {
        if level < Self::MIN || level > Self::MAX {
            return Err(WriteError::InvalidOption {
                detail: "Gzip compression level must be in 1..=12",
            });
        }
        Ok(Self(level))
    }

    /// The numeric compression level.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for GzipLevel {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Validated Brotli compression level (`0..=11`, default `1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BrotliLevel(u32);

impl BrotliLevel {
    /// Minimum Brotli quality (`0`).
    pub const MIN: u32 = 0;
    /// Default Brotli quality (`1`).
    pub const DEFAULT: Self = Self(1);
    /// Maximum Brotli quality (`11`).
    pub const MAX: u32 = 11;

    /// Validates a Brotli quality level in `0..=11`.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::InvalidOption`] if `level` is outside `0..=11`.
    pub const fn new(level: u32) -> Result<Self, WriteError> {
        if level > Self::MAX {
            return Err(WriteError::InvalidOption {
                detail: "Brotli compression level must be in 0..=11",
            });
        }
        Ok(Self(level))
    }

    /// The numeric quality level.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for BrotliLevel {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Page compression codec and optional compression level for writing Parquet files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Compression {
    /// No compression.
    #[default]
    Uncompressed,
    /// Snappy raw block compression.
    Snappy,
    /// Gzip (RFC 1952) with configurable level (`1..=12`, default `6`).
    Gzip(GzipLevel),
    /// LZO (`LZO1X`) with Hadoop block framing.
    Lzo,
    /// Brotli with configurable quality (`0..=11`, default `1`).
    Brotli(BrotliLevel),
    /// Legacy Hadoop-framed LZ4.
    Lz4,
    /// Zstandard with configurable level (`-7..=22`, default `3`).
    Zstd(ZstdLevel),
    /// Raw LZ4 block format.
    Lz4Raw,
}

impl Compression {
    /// The Parquet wire [`CompressionCodec`] corresponding to this setting.
    #[must_use]
    pub const fn codec(self) -> CompressionCodec {
        match self {
            Self::Uncompressed => CompressionCodec::Uncompressed,
            Self::Snappy => CompressionCodec::Snappy,
            Self::Gzip(_) => CompressionCodec::Gzip,
            Self::Lzo => CompressionCodec::Lzo,
            Self::Brotli(_) => CompressionCodec::Brotli,
            Self::Lz4 => CompressionCodec::Lz4,
            Self::Zstd(_) => CompressionCodec::Zstd,
            Self::Lz4Raw => CompressionCodec::Lz4Raw,
        }
    }

    /// Checks that this compression codec is compiled into the current build.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::UnsupportedCodec`] if the Cargo feature for this codec is
    /// disabled.
    pub const fn check_supported(self) -> Result<(), WriteError> {
        match self {
            Self::Uncompressed => Ok(()),
            #[cfg(feature = "snappy")]
            Self::Snappy => Ok(()),
            #[cfg(feature = "gzip")]
            Self::Gzip(_) => Ok(()),
            #[cfg(feature = "lzo")]
            Self::Lzo => Ok(()),
            #[cfg(feature = "brotli")]
            Self::Brotli(_) => Ok(()),
            #[cfg(feature = "lz4")]
            Self::Lz4 | Self::Lz4Raw => Ok(()),
            #[cfg(feature = "zstd")]
            Self::Zstd(_) => Ok(()),
            #[cfg(not(feature = "snappy"))]
            Self::Snappy => Err(WriteError::UnsupportedCodec {
                codec: CompressionCodec::Snappy,
            }),
            #[cfg(not(feature = "gzip"))]
            Self::Gzip(_) => Err(WriteError::UnsupportedCodec {
                codec: CompressionCodec::Gzip,
            }),
            #[cfg(not(feature = "lzo"))]
            Self::Lzo => Err(WriteError::UnsupportedCodec {
                codec: CompressionCodec::Lzo,
            }),
            #[cfg(not(feature = "brotli"))]
            Self::Brotli(_) => Err(WriteError::UnsupportedCodec {
                codec: CompressionCodec::Brotli,
            }),
            #[cfg(not(feature = "lz4"))]
            Self::Lz4 => Err(WriteError::UnsupportedCodec {
                codec: CompressionCodec::Lz4,
            }),
            #[cfg(not(feature = "lz4"))]
            Self::Lz4Raw => Err(WriteError::UnsupportedCodec {
                codec: CompressionCodec::Lz4Raw,
            }),
            #[cfg(not(feature = "zstd"))]
            Self::Zstd(_) => Err(WriteError::UnsupportedCodec {
                codec: CompressionCodec::Zstd,
            }),
        }
    }
}

/// Reusable compressor contexts and shared page scratch buffers for one worker thread.
///
/// Pass a single [`Compressors`] across every column written sequentially on a thread;
/// callers writing columns in parallel keep one per thread. Codec contexts are lazily
/// allocated on first use, and scratch buffers grow monotonically without per-page
/// zero-filling.
#[derive(Default)]
pub struct Compressors {
    /// Reusable uncompressed page assembly buffer (levels + values for V1, or selector
    /// trial staging).
    pub(crate) page_scratch: Vec<u8>,
    /// Reusable compression output buffer. `len` tracks the initialized high-water mark
    /// when a codec writes into `&mut [u8]`.
    pub(crate) compress_scratch: Vec<u8>,
    #[cfg(feature = "snappy")]
    snappy: Option<Box<snap::raw::Encoder>>,
    #[cfg(feature = "zstd")]
    zstd: Option<(zstd::zstd_safe::CCtx<'static>, i32)>,
    #[cfg(feature = "gzip")]
    gzip_cache: Vec<(u32, libdeflater::Compressor)>,
}

impl fmt::Debug for Compressors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("Compressors");
        s.field("page_scratch_cap", &self.page_scratch.capacity());
        s.field("compress_scratch_cap", &self.compress_scratch.capacity());
        #[cfg(feature = "snappy")]
        s.field("snappy_initialized", &self.snappy.is_some());
        #[cfg(feature = "zstd")]
        s.field("zstd_initialized", &self.zstd.is_some());
        #[cfg(feature = "gzip")]
        s.field("gzip_cached_levels", &self.gzip_cache.len());
        s.finish_non_exhaustive()
    }
}

/// Ensures `buf` has at least `needed` initialized bytes without zero-filling already
/// initialized capacity.
#[cfg(any(
    feature = "snappy",
    feature = "gzip",
    feature = "lz4",
    feature = "zstd"
))]
#[inline]
fn grow_scratch(buf: &mut Vec<u8>, needed: usize) {
    if buf.len() < needed {
        buf.resize(needed, 0);
    }
}

impl Compressors {
    /// Creates a new [`Compressors`] with no codec contexts or scratch allocated yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Compresses `input` with `compression` into `self.compress_scratch`, returning the
    /// number of compressed bytes written at `&self.compress_scratch[..written]`.
    ///
    /// For [`Compression::Uncompressed`], callers should use `input` directly without
    /// calling this method; if called, it copies `input` into `compress_scratch`.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::UnsupportedCodec`] if the codec feature is disabled or
    /// [`WriteError::CompressionFailed`] if compression fails.
    pub(crate) fn compress_into_scratch(
        &mut self,
        compression: Compression,
        input: &[u8],
    ) -> Result<usize, WriteError> {
        compression.check_supported()?;
        match compression {
            Compression::Uncompressed => {
                self.compress_scratch.clear();
                self.compress_scratch.extend_from_slice(input);
                Ok(input.len())
            }
            #[cfg(feature = "snappy")]
            Compression::Snappy => {
                let bound = snap::raw::max_compress_len(input.len());
                grow_scratch(&mut self.compress_scratch, bound);
                let encoder = self
                    .snappy
                    .get_or_insert_with(|| Box::new(snap::raw::Encoder::new()));
                match encoder.compress(input, &mut self.compress_scratch[..bound]) {
                    Ok(written) => Ok(written),
                    Err(_err) => Err(WriteError::CompressionFailed {
                        codec: CompressionCodec::Snappy,
                        detail: "snappy compression failed",
                    }),
                }
            }
            #[cfg(feature = "zstd")]
            Compression::Zstd(level) => {
                let target_level = level.get();
                let bound = zstd::zstd_safe::compress_bound(input.len());
                grow_scratch(&mut self.compress_scratch, bound);
                let (cctx, last_level) = self
                    .zstd
                    .get_or_insert_with(|| (zstd::zstd_safe::CCtx::create(), target_level));
                if *last_level >= 10 && target_level < *last_level {
                    // Release oversized hash/chain tables only when dropping from very high levels.
                    let _ = cctx.reset(zstd::zstd_safe::ResetDirective::SessionAndParameters);
                }
                *last_level = target_level;
                if let Ok(written) =
                    cctx.compress(&mut self.compress_scratch[..bound], input, target_level)
                {
                    Ok(written)
                } else {
                    let _ = cctx.reset(zstd::zstd_safe::ResetDirective::SessionOnly);
                    Err(WriteError::CompressionFailed {
                        codec: CompressionCodec::Zstd,
                        detail: "zstd compression failed",
                    })
                }
            }
            #[cfg(feature = "gzip")]
            Compression::Gzip(level) => {
                let target_level = level.get();
                let compressor = gzip_compressor_for_level(&mut self.gzip_cache, target_level)?;
                let bound = compressor.gzip_compress_bound(input.len());
                grow_scratch(&mut self.compress_scratch, bound);
                match compressor.gzip_compress(input, &mut self.compress_scratch[..bound]) {
                    Ok(written) => Ok(written),
                    Err(_err) => Err(WriteError::CompressionFailed {
                        codec: CompressionCodec::Gzip,
                        detail: "gzip compression failed",
                    }),
                }
            }
            #[cfg(feature = "lz4")]
            Compression::Lz4Raw => compress_lz4_raw(input, &mut self.compress_scratch),
            #[cfg(feature = "lz4")]
            Compression::Lz4 => compress_lz4_hadoop(input, &mut self.compress_scratch),
            #[cfg(feature = "brotli")]
            Compression::Brotli(level) => {
                compress_brotli(input, level.get(), &mut self.compress_scratch)
            }
            #[cfg(feature = "lzo")]
            Compression::Lzo => compress_lzo_hadoop(input, &mut self.compress_scratch),
            #[cfg(not(all(
                feature = "snappy",
                feature = "gzip",
                feature = "lzo",
                feature = "brotli",
                feature = "lz4",
                feature = "zstd"
            )))]
            _ => Err(WriteError::UnsupportedCodec {
                codec: compression.codec(),
            }),
        }
    }
}

#[cfg(feature = "gzip")]
fn gzip_compressor_for_level(
    cache: &mut Vec<(u32, libdeflater::Compressor)>,
    level: u32,
) -> Result<&mut libdeflater::Compressor, WriteError> {
    if let Some(pos) = cache.iter().position(|(cached, _)| *cached == level) {
        return Ok(&mut cache[pos].1);
    }
    let Ok(lvl) = libdeflater::CompressionLvl::new(level.cast_signed()) else {
        return Err(WriteError::InvalidOption {
            detail: "Gzip compression level out of range",
        });
    };
    if cache.len() >= GZIP_CACHE_SLOTS {
        cache.remove(0);
    }
    let idx = cache.len();
    cache.push((level, libdeflater::Compressor::new(lvl)));
    Ok(&mut cache[idx].1)
}

#[cfg(feature = "lz4")]
fn compress_lz4_raw(input: &[u8], scratch: &mut Vec<u8>) -> Result<usize, WriteError> {
    if input.is_empty() {
        grow_scratch(scratch, LZ4_EMPTY_BLOCK.len());
        scratch[..LZ4_EMPTY_BLOCK.len()].copy_from_slice(&LZ4_EMPTY_BLOCK);
        return Ok(LZ4_EMPTY_BLOCK.len());
    }
    if input.len() > LZ4_MAX_INPUT_SIZE {
        return Err(WriteError::CompressionFailed {
            codec: CompressionCodec::Lz4Raw,
            detail: "input exceeds LZ4 maximum block size",
        });
    }
    let bound = lzzzz::lz4::max_compressed_size(input.len());
    grow_scratch(scratch, bound);
    match lzzzz::lz4::compress(input, &mut scratch[..bound], lzzzz::lz4::ACC_LEVEL_DEFAULT) {
        Ok(written) => Ok(written),
        Err(_err) => Err(WriteError::CompressionFailed {
            codec: CompressionCodec::Lz4Raw,
            detail: "lz4 raw compression failed",
        }),
    }
}

#[cfg(feature = "lz4")]
fn compress_lz4_hadoop(input: &[u8], scratch: &mut Vec<u8>) -> Result<usize, WriteError> {
    if input.is_empty() {
        grow_scratch(scratch, 4);
        scratch[..4].copy_from_slice(&0_u32.to_be_bytes());
        return Ok(4);
    }
    if input.len() > LZ4_MAX_INPUT_SIZE {
        return Err(WriteError::CompressionFailed {
            codec: CompressionCodec::Lz4,
            detail: "input exceeds LZ4 Hadoop maximum chunk size",
        });
    }
    let bound = lzzzz::lz4::max_compressed_size(input.len());
    let total_needed = bound.checked_add(8).ok_or(WriteError::CompressionFailed {
        codec: CompressionCodec::Lz4,
        detail: "lz4 Hadoop compressed buffer overflow",
    })?;
    grow_scratch(scratch, total_needed);
    let Ok(written) = lzzzz::lz4::compress(
        input,
        &mut scratch[8..8 + bound],
        lzzzz::lz4::ACC_LEVEL_DEFAULT,
    ) else {
        return Err(WriteError::CompressionFailed {
            codec: CompressionCodec::Lz4,
            detail: "lz4 Hadoop compression failed",
        });
    };
    scratch[0..4].copy_from_slice(&(input.len() as u32).to_be_bytes());
    scratch[4..8].copy_from_slice(&(written as u32).to_be_bytes());
    Ok(8 + written)
}

#[cfg(feature = "brotli")]
fn compress_brotli(input: &[u8], level: u32, scratch: &mut Vec<u8>) -> Result<usize, WriteError> {
    let mut params = brotli::enc::BrotliEncoderInitParams();
    params.quality = level.cast_signed();
    params.size_hint = input.len();
    scratch.clear();
    let mut reader = input;
    if brotli::BrotliCompress(&mut reader, scratch, &params).is_err() {
        return Err(WriteError::CompressionFailed {
            codec: CompressionCodec::Brotli,
            detail: "brotli compression failed",
        });
    }
    Ok(scratch.len())
}

#[cfg(feature = "lzo")]
fn compress_lzo_hadoop(input: &[u8], scratch: &mut Vec<u8>) -> Result<usize, WriteError> {
    if input.is_empty() {
        scratch.clear();
        scratch.extend_from_slice(&0_u32.to_be_bytes());
        scratch.extend_from_slice(&(LZO1X_EMPTY_BLOCK.len() as u32).to_be_bytes());
        scratch.extend_from_slice(&LZO1X_EMPTY_BLOCK);
        return Ok(scratch.len());
    }
    let Ok(uncompressed_len) = u32::try_from(input.len()) else {
        return Err(WriteError::CompressionFailed {
            codec: CompressionCodec::Lzo,
            detail: "input exceeds LZO Hadoop chunk size",
        });
    };
    let Ok(compressed) = lzokay::compress::compress(input) else {
        return Err(WriteError::CompressionFailed {
            codec: CompressionCodec::Lzo,
            detail: "lzo compression failed",
        });
    };
    let Ok(compressed_len) = u32::try_from(compressed.len()) else {
        return Err(WriteError::CompressionFailed {
            codec: CompressionCodec::Lzo,
            detail: "lzo compressed output exceeds u32::MAX",
        });
    };
    scratch.clear();
    scratch.extend_from_slice(&uncompressed_len.to_be_bytes());
    scratch.extend_from_slice(&compressed_len.to_be_bytes());
    scratch.extend_from_slice(&compressed);
    Ok(scratch.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::codec::{Codec, Codecs};

    #[test]
    fn all_enabled_codecs_roundtrip_nonempty_and_empty() {
        let mut compressors = Compressors::new();
        let mut codecs = Codecs::new();
        let payload: Vec<u8> = (0..4096_u32).map(|i| ((i / 7) ^ (i % 13)) as u8).collect();

        let cases = [
            Compression::Uncompressed,
            Compression::Snappy,
            Compression::Gzip(GzipLevel::DEFAULT),
            Compression::Lzo,
            Compression::Brotli(BrotliLevel::DEFAULT),
            Compression::Lz4,
            Compression::Zstd(ZstdLevel::DEFAULT),
            Compression::Lz4Raw,
        ];

        for compression in cases {
            if compression.check_supported().is_err() {
                continue;
            }
            for input in [&payload[..], &[][..]] {
                let written = compressors
                    .compress_into_scratch(compression, input)
                    .unwrap();
                let compressed = compressors.compress_scratch[..written].to_vec();
                if let Some(codec) = Codec::of(compression.codec()).unwrap() {
                    let mut out = vec![0_u8; input.len()];
                    codecs.decompress(codec, &compressed, &mut out).unwrap();
                    assert_eq!(out, input, "codec={compression:?} len={}", input.len());
                } else {
                    assert_eq!(compressed, input);
                }
            }
        }
    }
}
