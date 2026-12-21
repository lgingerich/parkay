//! Decompressing a page's bytes: one interface over every codec, so a codec's crate can
//! be changed without touching what calls it.

#[cfg(feature = "brotli")]
mod brotli;
mod compress;
#[cfg(feature = "gzip")]
mod gzip;
#[cfg(any(feature = "lz4", feature = "lzo"))]
mod hadoop;
#[cfg(feature = "lz4")]
mod lz4;
#[cfg(feature = "lzo")]
mod lzo;

pub use compress::{BrotliLevel, Compression, Compressors, GzipLevel, ZstdLevel};

use std::fmt;

#[cfg(feature = "brotli")]
use brotli::{BrotliBuffers, decompress_brotli};
#[cfg(feature = "gzip")]
use gzip::decompress_gzip;
#[cfg(feature = "lz4")]
use lz4::{decompress_lz4_hadoop, decompress_lz4_raw};
#[cfg(feature = "lzo")]
use lzo::decompress_lzo;

use crate::errors::PageError;
use crate::types::CompressionCodec;

/// The codecs a page can be decompressed with. A page stored as it is has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Codec {
    /// Snappy, as a raw block.
    #[cfg(feature = "snappy")]
    Snappy,
    /// Gzip: one member or several back to back.
    #[cfg(feature = "gzip")]
    Gzip,
    /// LZ4 in the older Hadoop framing (with raw-block fallback for legacy writers).
    #[cfg(feature = "lz4")]
    Lz4,
    /// Brotli.
    #[cfg(feature = "brotli")]
    Brotli,
    /// Zstandard.
    #[cfg(feature = "zstd")]
    Zstd,
    /// LZ4 raw block format.
    #[cfg(feature = "lz4")]
    Lz4Raw,
    /// LZO (`LZO1X`) in Hadoop framing (with raw-block fallback).
    #[cfg(feature = "lzo")]
    Lzo,
}

impl Codec {
    /// The codec for a chunk's [`CompressionCodec`]: `Ok(None)` for pages stored as they
    /// are, or `Err` with a codec that is not supported or whose Cargo feature is
    /// disabled.
    #[cfg_attr(
        all(
            feature = "snappy",
            feature = "gzip",
            feature = "brotli",
            feature = "lz4",
            feature = "zstd",
            feature = "lzo"
        ),
        expect(
            clippy::unnecessary_wraps,
            reason = "returns Err when a codec feature is disabled"
        )
    )]
    pub(crate) const fn of(codec: CompressionCodec) -> Result<Option<Self>, CompressionCodec> {
        match codec {
            CompressionCodec::Uncompressed => Ok(None),
            #[cfg(feature = "snappy")]
            CompressionCodec::Snappy => Ok(Some(Self::Snappy)),
            #[cfg(feature = "gzip")]
            CompressionCodec::Gzip => Ok(Some(Self::Gzip)),
            #[cfg(feature = "lz4")]
            CompressionCodec::Lz4 => Ok(Some(Self::Lz4)),
            #[cfg(feature = "brotli")]
            CompressionCodec::Brotli => Ok(Some(Self::Brotli)),
            #[cfg(feature = "zstd")]
            CompressionCodec::Zstd => Ok(Some(Self::Zstd)),
            #[cfg(feature = "lz4")]
            CompressionCodec::Lz4Raw => Ok(Some(Self::Lz4Raw)),
            #[cfg(feature = "lzo")]
            CompressionCodec::Lzo => Ok(Some(Self::Lzo)),
            #[cfg(not(feature = "snappy"))]
            CompressionCodec::Snappy => Err(codec),
            #[cfg(not(feature = "gzip"))]
            CompressionCodec::Gzip => Err(codec),
            #[cfg(not(feature = "lz4"))]
            CompressionCodec::Lz4 | CompressionCodec::Lz4Raw => Err(codec),
            #[cfg(not(feature = "brotli"))]
            CompressionCodec::Brotli => Err(codec),
            #[cfg(not(feature = "zstd"))]
            CompressionCodec::Zstd => Err(codec),
            #[cfg(not(feature = "lzo"))]
            CompressionCodec::Lzo => Err(codec),
        }
    }
}

/// The decompressors' reusable state.
///
/// Keep one and pass it to every read: it is shared by all the columns a caller reads
/// one after another, and a caller reading on several threads keeps one for each.
#[derive(Default)]
pub struct Codecs {
    #[cfg(feature = "snappy")]
    snappy: snap::raw::Decoder,
    /// Lazily allocated so callers reading uncompressed, Snappy, or LZ4 chunks never
    /// allocate a Zstd decompression context.
    #[cfg(feature = "zstd")]
    zstd: Option<zstd::zstd_safe::DCtx<'static>>,
    /// Lazily allocated, as the Zstd context is.
    #[cfg(feature = "gzip")]
    gzip: Option<libdeflater::Decompressor>,
    #[cfg(feature = "brotli")]
    brotli: BrotliBuffers,
}

impl fmt::Debug for Codecs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("Codecs");
        #[cfg(feature = "zstd")]
        s.field("zstd_initialized", &self.zstd.is_some());
        #[cfg(feature = "gzip")]
        s.field("gzip_initialized", &self.gzip.is_some());
        #[cfg(feature = "brotli")]
        s.field("brotli_initialized", &self.brotli.is_initialized());
        s.finish_non_exhaustive()
    }
}

impl Codecs {
    /// Decompressors that have decompressed nothing yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decompresses `input` straight into `output`, which must be exactly the size the
    /// page's header gives for the decompressed page.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not well-formed for `codec`, or decompresses to
    /// any other size than `output`'s. `output` may then hold anything.
    #[cfg_attr(
        all(
            any(feature = "lz4", feature = "lzo"),
            not(any(
                feature = "snappy",
                feature = "gzip",
                feature = "brotli",
                feature = "zstd"
            ))
        ),
        expect(
            clippy::unused_self,
            clippy::needless_pass_by_ref_mut,
            reason = "other codec features use &mut self"
        )
    )]
    pub(crate) fn decompress(
        &mut self,
        codec: Codec,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<(), PageError> {
        debug_assert!(u32::try_from(output.len()).is_ok());
        #[cfg(not(any(
            feature = "snappy",
            feature = "gzip",
            feature = "brotli",
            feature = "lz4",
            feature = "zstd",
            feature = "lzo"
        )))]
        let _ = (self, input, output);
        match codec {
            #[cfg(feature = "snappy")]
            Codec::Snappy => decompress_snappy(&mut self.snappy, input, output),
            #[cfg(feature = "lz4")]
            Codec::Lz4Raw => decompress_lz4_raw(input, output, CompressionCodec::Lz4Raw),
            #[cfg(feature = "lz4")]
            Codec::Lz4 => decompress_lz4_hadoop(input, output),
            #[cfg(feature = "lzo")]
            Codec::Lzo => decompress_lzo(input, output),
            #[cfg(feature = "brotli")]
            Codec::Brotli => decompress_brotli(&mut self.brotli, input, output),
            #[cfg(feature = "gzip")]
            Codec::Gzip => {
                let inflater = self.gzip.get_or_insert_with(libdeflater::Decompressor::new);
                decompress_gzip(inflater, input, output)
            }
            #[cfg(feature = "zstd")]
            Codec::Zstd => {
                let decoder = self.zstd.get_or_insert_with(zstd::zstd_safe::DCtx::create);
                decompress_zstd(decoder, input, output)
            }
        }
    }
}

/// Builds [`PageError::DecompressedSize`] for a buffer whose length fits a `u32`.
#[cfg(any(
    feature = "snappy",
    feature = "gzip",
    feature = "brotli",
    feature = "lz4",
    feature = "zstd",
    feature = "lzo"
))]
#[cold]
pub(super) fn decompressed_size_error(expected_len: usize, found: u64) -> PageError {
    PageError::DecompressedSize {
        expected: u32::try_from(expected_len).unwrap_or(u32::MAX),
        found,
    }
}

#[cfg(feature = "snappy")]
fn decompress_snappy(
    decoder: &mut snap::raw::Decoder,
    input: &[u8],
    output: &mut [u8],
) -> Result<(), PageError> {
    let failed = PageError::Decompression {
        codec: CompressionCodec::Snappy,
    };
    // `snap::raw::decompress_len` returns `Ok(0)` for an empty slice, even though a
    // valid Snappy block always starts with its length varint.
    if input.is_empty() {
        return Err(failed);
    }
    // The block states its decompressed size up front, so a block of another size than
    // the header promised is refused before anything is written.
    let Ok(found) = snap::raw::decompress_len(input) else {
        return Err(failed);
    };
    if found != output.len() {
        return Err(decompressed_size_error(output.len(), found as u64));
    }
    // `snap::raw::Decoder::decompress` is pure Rust and bounds-checks both `input` and
    // `output` internally (it has no unchecked mode or bounds-check flag), so no extra
    // slice/length guard is needed here.
    match decoder.decompress(input, output) {
        Ok(written) if written == output.len() => Ok(()),
        Ok(_) | Err(_) => Err(failed),
    }
}

#[cfg(feature = "zstd")]
fn decompress_zstd(
    decoder: &mut zstd::zstd_safe::DCtx<'static>,
    input: &[u8],
    output: &mut [u8],
) -> Result<(), PageError> {
    let failed = PageError::Decompression {
        codec: CompressionCodec::Zstd,
    };
    // `ZSTD_decompressDCtx` treats a 0-byte input as 0 frames and returns `Ok(0)`,
    // which would accept an empty page with no Zstd frame.
    if input.is_empty() {
        return Err(failed);
    }
    // `DCtx::decompress` calls C `ZSTD_decompressDCtx` with `usize`/`size_t` capacities:
    // `libzstd` bounds-checks both `input` and `output` internally (no `i32::MAX`
    // truncation hazard, and frame content checksums stay enabled by default), so no
    // extra length/bounds guard is needed here.
    match decoder.decompress(output, input) {
        Ok(written) if written == output.len() => Ok(()),
        Ok(written) => Err(decompressed_size_error(output.len(), written as u64)),
        Err(code) => {
            if zstd::zstd_safe::is_error_kind(
                code,
                zstd::zstd_safe::zstd_sys::ZSTD_ErrorCode::ZSTD_error_dstSize_tooSmall,
            ) && let Ok(Some(found)) = zstd::zstd_safe::get_frame_content_size(input)
                && found > output.len() as u64
            {
                return Err(decompressed_size_error(output.len(), found));
            }
            Err(failed)
        }
    }
}

#[cfg(test)]
#[cfg(any(feature = "snappy", feature = "zstd"))]
mod tests {
    use super::*;
    #[cfg(all(
        feature = "snappy",
        feature = "gzip",
        feature = "lz4",
        feature = "lzo",
        feature = "zstd"
    ))]
    use crate::page::codec::gzip::gzip_compress;
    #[cfg(all(
        feature = "snappy",
        feature = "gzip",
        feature = "lz4",
        feature = "lzo",
        feature = "zstd"
    ))]
    use crate::page::codec::lz4::{lz4_hadoop_frame, lz4_raw_compress};
    #[cfg(all(
        feature = "snappy",
        feature = "gzip",
        feature = "lz4",
        feature = "lzo",
        feature = "zstd"
    ))]
    use crate::page::codec::lzo::{lzo_hadoop_frame, lzo_raw_compress};

    #[cfg(all(
        feature = "snappy",
        feature = "gzip",
        feature = "lz4",
        feature = "lzo",
        feature = "zstd"
    ))]
    fn test_payloads() -> [Vec<u8>; 3] {
        let repeated = vec![0x42_u8; 4096];
        let varied: Vec<u8> = (0..1024_u32)
            .flat_map(|index| index.wrapping_mul(2_654_435_761).to_le_bytes())
            .collect();
        [Vec::new(), repeated, varied]
    }

    #[cfg(all(
        feature = "snappy",
        feature = "gzip",
        feature = "lz4",
        feature = "lzo",
        feature = "zstd"
    ))]
    #[test]
    fn every_codec_round_trips_empty_compressible_and_incompressible_blocks() {
        let compressors: [(Codec, fn(&[u8]) -> Vec<u8>); 7] = [
            (Codec::Gzip, gzip_compress),
            (Codec::Snappy, |plain| {
                snap::raw::Encoder::new().compress_vec(plain).unwrap()
            }),
            (Codec::Lz4Raw, lz4_raw_compress),
            (Codec::Lz4, |plain| lz4_hadoop_frame(&[&[plain]])),
            (Codec::Lzo, |plain| lzo_hadoop_frame(&[&[plain]])),
            (Codec::Lzo, lzo_raw_compress),
            (Codec::Zstd, |plain| zstd::bulk::compress(plain, 3).unwrap()),
        ];
        let mut codecs = Codecs::new();
        for (codec, compress) in compressors {
            for plain in test_payloads() {
                let compressed = compress(&plain);
                let mut output = vec![0xAA_u8; plain.len()];
                codecs.decompress(codec, &compressed, &mut output).unwrap();
                assert_eq!(output, plain, "{codec:?}");
            }
        }
    }

    #[cfg(feature = "snappy")]
    #[test]
    fn snappy_rejects_mismatched_decompressed_size_without_writing() {
        let plain = [7_u8; 64];
        let compressed = snap::raw::Encoder::new().compress_vec(&plain).unwrap();
        let mut codecs = Codecs::new();
        for expected in [0_usize, 63, 65] {
            let mut output = vec![0xCC_u8; expected];
            assert_eq!(
                codecs.decompress(Codec::Snappy, &compressed, &mut output),
                Err(PageError::DecompressedSize {
                    expected: u32::try_from(expected).unwrap(),
                    found: 64,
                })
            );
            assert!(
                output.iter().all(|&byte| byte == 0xCC),
                "output must be untouched on size mismatch"
            );
        }
    }

    #[cfg(feature = "snappy")]
    #[test]
    fn snappy_rejects_empty_truncated_and_corrupt_input() {
        let mut codecs = Codecs::new();
        let mut output = [0_u8; 16];
        for bad in [&[][..], &[0x80][..], &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF][..]] {
            assert_eq!(
                codecs.decompress(Codec::Snappy, bad, &mut output),
                Err(PageError::Decompression {
                    codec: CompressionCodec::Snappy,
                })
            );
        }
        let truncated_body = [16_u8, 0x00, 0x01];
        assert_eq!(
            codecs.decompress(Codec::Snappy, &truncated_body, &mut output),
            Err(PageError::Decompression {
                codec: CompressionCodec::Snappy,
            })
        );
        let bad_copy = [16_u8, 0x01, 0x01];
        assert_eq!(
            codecs.decompress(Codec::Snappy, &bad_copy, &mut output),
            Err(PageError::Decompression {
                codec: CompressionCodec::Snappy,
            })
        );
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn zstd_reads_concatenated_frames() {
        let mut codecs = Codecs::new();
        // Concatenated frames are a valid Zstd stream.
        let mut multi = zstd::bulk::compress(b"first ", 1).unwrap();
        multi.extend_from_slice(&zstd::bulk::compress(b"second", 3).unwrap());
        let mut output = [0_u8; 12];
        codecs.decompress(Codec::Zstd, &multi, &mut output).unwrap();
        assert_eq!(&output, b"first second");
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn zstd_rejects_size_mismatch_and_corrupt_input_and_recovers() {
        let mut codecs = Codecs::new();
        let plain = [5_u8; 64];
        let compressed = zstd::bulk::compress(&plain, 3).unwrap();
        let mut too_large = vec![0_u8; 65];
        assert_eq!(
            codecs.decompress(Codec::Zstd, &compressed, &mut too_large),
            Err(PageError::DecompressedSize {
                expected: 65,
                found: 64,
            })
        );
        let mut too_small = vec![0_u8; 63];
        assert_eq!(
            codecs.decompress(Codec::Zstd, &compressed, &mut too_small),
            Err(PageError::DecompressedSize {
                expected: 63,
                found: 64,
            })
        );
        // Empty, bad magic, truncated frame, and trailing garbage.
        let mut trailing = compressed.clone();
        trailing.extend_from_slice(&[0xDE, 0xAD]);
        for bad in [
            &[][..],
            &[0, 1, 2, 3][..],
            &compressed[..compressed.len() - 1],
            &trailing[..],
        ] {
            let mut out = vec![0_u8; 64];
            assert_eq!(
                codecs.decompress(Codec::Zstd, bad, &mut out),
                Err(PageError::Decompression {
                    codec: CompressionCodec::Zstd,
                })
            );
        }
        // Context stays usable after errors.
        let mut out = vec![0_u8; 64];
        codecs
            .decompress(Codec::Zstd, &compressed, &mut out)
            .unwrap();
        assert_eq!(out, plain);
    }
}
