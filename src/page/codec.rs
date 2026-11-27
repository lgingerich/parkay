//! Decompressing a page's bytes: one interface over every codec, so a codec's crate can
//! be changed without touching what calls it.

use std::fmt;

use super::errors::PageError;
use crate::metadata::CompressionCodec;

/// The codecs a page can be decompressed with.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Codec {
    /// The page's bytes are its values: nothing to decompress.
    #[default]
    Uncompressed,
    /// Snappy, as a raw block.
    Snappy,
    /// LZ4 in the older Hadoop framing (with raw-block fallback for legacy writers).
    Lz4,
    /// Zstandard.
    Zstd,
    /// LZ4 raw block format.
    Lz4Raw,
}

impl Codec {
    /// The codec for a chunk's [`CompressionCodec`], or `None` for one that is not read
    /// yet.
    pub(crate) const fn of(codec: CompressionCodec) -> Option<Self> {
        match codec {
            CompressionCodec::Uncompressed => Some(Self::Uncompressed),
            CompressionCodec::Snappy => Some(Self::Snappy),
            CompressionCodec::Lz4 => Some(Self::Lz4),
            CompressionCodec::Zstd => Some(Self::Zstd),
            CompressionCodec::Lz4Raw => Some(Self::Lz4Raw),
            CompressionCodec::Gzip | CompressionCodec::Lzo | CompressionCodec::Brotli => None,
        }
    }
}

/// The decompressors' reusable state.
///
/// Keep one and pass it to every read: it is shared by all the columns a caller reads
/// one after another, and a caller reading on several threads keeps one for each.
#[derive(Default)]
pub struct Codecs {
    snappy: snap::raw::Decoder,
    /// Lazily allocated so callers reading uncompressed, Snappy, or LZ4 chunks never
    /// allocate a Zstd decompression context.
    zstd: Option<zstd::zstd_safe::DCtx<'static>>,
}

impl fmt::Debug for Codecs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Codecs")
            .field("zstd_initialized", &self.zstd.is_some())
            .finish_non_exhaustive()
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
    pub(crate) fn decompress(
        &mut self,
        codec: Codec,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<(), PageError> {
        debug_assert!(u32::try_from(output.len()).is_ok());
        match codec {
            Codec::Snappy => decompress_snappy(&mut self.snappy, input, output),
            Codec::Lz4Raw => decompress_lz4_raw(input, output, CompressionCodec::Lz4Raw),
            Codec::Lz4 => decompress_lz4_hadoop(input, output),
            Codec::Zstd => {
                let decoder = self.zstd.get_or_insert_with(zstd::zstd_safe::DCtx::create);
                decompress_zstd(decoder, input, output)
            }
            Codec::Uncompressed => {
                debug_assert!(false, "an uncompressed page is read in place");
                Err(PageError::Decompression {
                    codec: CompressionCodec::Uncompressed,
                })
            }
        }
    }
}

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
        return Err(PageError::DecompressedSize {
            expected: u32::try_from(output.len()).unwrap_or(u32::MAX),
            found: found as u64,
        });
    }
    // `snap::raw::Decoder::decompress` is pure Rust and bounds-checks both `input` and
    // `output` internally (it has no unchecked mode or bounds-check flag), so no extra
    // slice/length guard is needed here.
    match decoder.decompress(input, output) {
        Ok(written) if written == output.len() => Ok(()),
        Ok(_) | Err(_) => Err(failed),
    }
}

fn decompress_lz4_block(input: &[u8], output: &mut [u8]) -> Option<usize> {
    // `lzzzz::lz4::decompress` calls C `LZ4_decompress_safe` (never the deprecated
    // unchecked `LZ4_decompress_fast`; `lzzzz` exposes no unchecked decode mode).
    // `LZ4_decompress_safe` bounds-checks both `input` and `output` and rejects
    // `input.is_empty()`, so we do not duplicate those checks here. However, `lzzzz`
    // casts slice lengths with `as c_int` without checking `i32::MAX`, so these two
    // `i32::try_from` checks are our sole guard against length truncation.
    if i32::try_from(input.len()).is_err() || i32::try_from(output.len()).is_err() {
        return None;
    }
    lzzzz::lz4::decompress(input, output).ok()
}

fn decompress_lz4_raw(
    input: &[u8],
    output: &mut [u8],
    codec: CompressionCodec,
) -> Result<(), PageError> {
    // No separate `input.is_empty()` check: `LZ4_decompress_safe` rejects `srcSize == 0`.
    match decompress_lz4_block(input, output) {
        Some(written) if written == output.len() => Ok(()),
        Some(written) => Err(PageError::DecompressedSize {
            expected: u32::try_from(output.len()).unwrap_or(u32::MAX),
            found: written as u64,
        }),
        None => Err(PageError::Decompression { codec }),
    }
}

/// Failure modes of the Hadoop LZ4 framing parser, distinguished so a structurally valid
/// frame with the wrong size reports `DecompressedSize` while non-Hadoop bytes fall back
/// to raw LZ4 for legacy writers.
enum HadoopError {
    Malformed,
    DecompressedSize {
        found: u64,
    },
    /// A chunk header declared more bytes than `output` has left, and its sub-block
    /// framing matched the remaining input.
    Oversized {
        declared: u64,
    },
}

/// Reads one `[u32 BE length][bytes]` sub-block from the front of `src`.
fn take_hadoop_block<'a>(src: &mut &'a [u8]) -> Option<&'a [u8]> {
    let (size_bytes, after_size) = src.split_first_chunk::<4>()?;
    let size = u32::from_be_bytes(*size_bytes) as usize;
    let (block, remaining) = after_size.split_at_checked(size)?;
    *src = remaining;
    Some(block)
}

fn try_decompress_hadoop(input: &[u8], output: &mut [u8]) -> Result<(), HadoopError> {
    if input.is_empty() {
        return Err(HadoopError::Malformed);
    }
    let mut src = input;
    let mut written = 0_usize;
    // Bounded: every pass consumes at least a 4-byte chunk length and at least one
    // 4-byte sub-block length from `src`.
    while !src.is_empty() {
        let Some((uncompressed_bytes, after_chunk_size)) = src.split_first_chunk::<4>() else {
            return Err(HadoopError::Malformed);
        };
        let chunk_uncompressed = u32::from_be_bytes(*uncompressed_bytes) as usize;
        src = after_chunk_size;
        // Proves `written + chunk_uncompressed <= output.len()`, so every sub-block
        // slice `&mut output[written..written + chunk_left]` below stays in bounds.
        if chunk_uncompressed > output.len() - written {
            if let Some((block_size_bytes, after_block_size)) = src.split_first_chunk::<4>()
                && u32::from_be_bytes(*block_size_bytes) as usize == after_block_size.len()
            {
                return Err(HadoopError::Oversized {
                    declared: written as u64 + chunk_uncompressed as u64,
                });
            }
            return Err(HadoopError::Malformed);
        }
        if chunk_uncompressed == 0 {
            // `parquet-rs` encodes an empty block as `[0u32 BE][1u32 BE][0u8]`.
            let Some(block) = take_hadoop_block(&mut src) else {
                return Err(HadoopError::Malformed);
            };
            if !block.is_empty() && block != [0] {
                return Err(HadoopError::Malformed);
            }
            continue;
        }
        let mut chunk_written = 0_usize;
        // Bounded: every pass consumes at least 5 bytes from `src` and advances
        // `chunk_written` by at least 1.
        while chunk_written < chunk_uncompressed {
            let Some(block) = take_hadoop_block(&mut src) else {
                return Err(HadoopError::Malformed);
            };
            if block.is_empty() {
                return Err(HadoopError::Malformed);
            }
            let chunk_left = chunk_uncompressed - chunk_written;
            let Some(decompressed) =
                decompress_lz4_block(block, &mut output[written..written + chunk_left])
            else {
                return Err(HadoopError::Malformed);
            };
            if decompressed == 0 {
                return Err(HadoopError::Malformed);
            }
            chunk_written += decompressed;
            written += decompressed;
        }
    }
    if written != output.len() {
        return Err(HadoopError::DecompressedSize {
            found: written as u64,
        });
    }
    Ok(())
}

fn decompress_lz4_hadoop(input: &[u8], output: &mut [u8]) -> Result<(), PageError> {
    let expected = u32::try_from(output.len()).unwrap_or(u32::MAX);
    match try_decompress_hadoop(input, output) {
        Ok(()) => Ok(()),
        Err(HadoopError::DecompressedSize { found }) => {
            Err(PageError::DecompressedSize { expected, found })
        }
        Err(HadoopError::Oversized { declared }) => {
            // Legacy writers stored raw LZ4 blocks under `CompressionCodec::Lz4`.
            if decompress_lz4_raw(input, output, CompressionCodec::Lz4).is_ok() {
                return Ok(());
            }
            Err(PageError::DecompressedSize {
                expected,
                found: declared,
            })
        }
        Err(HadoopError::Malformed) => {
            // Legacy writers stored raw LZ4 blocks under `CompressionCodec::Lz4`.
            if decompress_lz4_raw(input, output, CompressionCodec::Lz4).is_ok() {
                return Ok(());
            }
            Err(PageError::Decompression {
                codec: CompressionCodec::Lz4,
            })
        }
    }
}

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
        Ok(written) => Err(PageError::DecompressedSize {
            expected: u32::try_from(output.len()).unwrap_or(u32::MAX),
            found: written as u64,
        }),
        Err(code) => {
            if zstd::zstd_safe::is_error_kind(
                code,
                zstd::zstd_safe::zstd_sys::ZSTD_ErrorCode::ZSTD_error_dstSize_tooSmall,
            ) && let Ok(Some(found)) = zstd::zstd_safe::get_frame_content_size(input)
                && found > output.len() as u64
            {
                return Err(PageError::DecompressedSize {
                    expected: u32::try_from(output.len()).unwrap_or(u32::MAX),
                    found,
                });
            }
            Err(failed)
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn test_payloads() -> [Vec<u8>; 3] {
        let repeated = vec![0x42_u8; 4096];
        let varied: Vec<u8> = (0..1024_u32)
            .flat_map(|index| index.wrapping_mul(2_654_435_761).to_le_bytes())
            .collect();
        [Vec::new(), repeated, varied]
    }

    fn lz4_raw_compress(plain: &[u8]) -> Vec<u8> {
        if plain.is_empty() {
            // Canonical 1-byte empty LZ4 block (`0x00` token), matching `LZ4_decompress_safe`
            // and `parquet-rs`.
            return vec![0];
        }
        let mut buf = vec![0_u8; lzzzz::lz4::max_compressed_size(plain.len())];
        let written = lzzzz::lz4::compress(plain, &mut buf, lzzzz::lz4::ACC_LEVEL_DEFAULT).unwrap();
        buf.truncate(written);
        buf
    }

    fn lz4_hadoop_frame(chunks: &[&[&[u8]]]) -> Vec<u8> {
        let mut out = Vec::new();
        for sub_blocks in chunks {
            let uncompressed: u32 = sub_blocks
                .iter()
                .map(|block| u32::try_from(block.len()).unwrap())
                .sum();
            out.extend_from_slice(&uncompressed.to_be_bytes());
            for block in *sub_blocks {
                let compressed = lz4_raw_compress(block);
                out.extend_from_slice(&u32::try_from(compressed.len()).unwrap().to_be_bytes());
                out.extend_from_slice(&compressed);
            }
        }
        out
    }

    #[test]
    fn codec_of_maps_every_compression_codec() {
        assert_eq!(
            Codec::of(CompressionCodec::Uncompressed),
            Some(Codec::Uncompressed)
        );
        assert_eq!(Codec::of(CompressionCodec::Snappy), Some(Codec::Snappy));
        assert_eq!(Codec::of(CompressionCodec::Lz4), Some(Codec::Lz4));
        assert_eq!(Codec::of(CompressionCodec::Zstd), Some(Codec::Zstd));
        assert_eq!(Codec::of(CompressionCodec::Lz4Raw), Some(Codec::Lz4Raw));
        for unsupported in [
            CompressionCodec::Gzip,
            CompressionCodec::Lzo,
            CompressionCodec::Brotli,
        ] {
            assert_eq!(Codec::of(unsupported), None, "{unsupported:?}");
        }
    }

    #[test]
    fn snappy_round_trips_empty_compressible_and_incompressible_blocks() {
        let mut encoder = snap::raw::Encoder::new();
        let mut codecs = Codecs::new();
        for plain in test_payloads() {
            let compressed = encoder.compress_vec(&plain).unwrap();
            let mut output = vec![0xAA_u8; plain.len()];
            codecs
                .decompress(Codec::Snappy, &compressed, &mut output)
                .unwrap();
            assert_eq!(output, plain);
        }
    }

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

    #[test]
    fn lz4_raw_round_trips_and_rejects_bad_size_or_input() {
        let mut codecs = Codecs::new();
        for plain in test_payloads() {
            let compressed = lz4_raw_compress(&plain);
            let mut output = vec![0xAA_u8; plain.len()];
            codecs
                .decompress(Codec::Lz4Raw, &compressed, &mut output)
                .unwrap();
            assert_eq!(output, plain);
        }
        let compressed = lz4_raw_compress(&[7_u8; 64]);
        let mut too_large = vec![0_u8; 65];
        assert_eq!(
            codecs.decompress(Codec::Lz4Raw, &compressed, &mut too_large),
            Err(PageError::DecompressedSize {
                expected: 65,
                found: 64,
            })
        );
        let mut too_small = vec![0_u8; 63];
        assert_eq!(
            codecs.decompress(Codec::Lz4Raw, &compressed, &mut too_small),
            Err(PageError::Decompression {
                codec: CompressionCodec::Lz4Raw,
            })
        );
        for bad in [&[][..], &[0xF0][..], &[0x00, 0x00, 0x00][..]] {
            let mut out = [0_u8; 16];
            assert_eq!(
                codecs.decompress(Codec::Lz4Raw, bad, &mut out),
                Err(PageError::Decompression {
                    codec: CompressionCodec::Lz4Raw,
                })
            );
        }
    }

    #[test]
    fn lz4_hadoop_round_trips_single_multi_chunk_multi_subblock_and_legacy_raw() {
        let mut codecs = Codecs::new();
        // Single-chunk, single-block (including empty).
        for plain in test_payloads() {
            let framed = lz4_hadoop_frame(&[&[&plain]]);
            let mut output = vec![0xAA_u8; plain.len()];
            codecs.decompress(Codec::Lz4, &framed, &mut output).unwrap();
            assert_eq!(output, plain);
        }
        // Multiple chunks (second chunk smaller than the first) and multiple sub-blocks
        // inside one chunk.
        let part_a = vec![1_u8; 300];
        let part_b = vec![2_u8; 200];
        let part_c = vec![3_u8; 50];
        let framed = lz4_hadoop_frame(&[&[&part_a, &part_b], &[&part_c]]);
        let mut expected = Vec::new();
        expected.extend_from_slice(&part_a);
        expected.extend_from_slice(&part_b);
        expected.extend_from_slice(&part_c);
        let mut output = vec![0_u8; expected.len()];
        codecs.decompress(Codec::Lz4, &framed, &mut output).unwrap();
        assert_eq!(output, expected);
        // Legacy raw LZ4 block under `CompressionCodec::Lz4`.
        let raw = lz4_raw_compress(&expected);
        let mut raw_output = vec![0_u8; expected.len()];
        codecs
            .decompress(Codec::Lz4, &raw, &mut raw_output)
            .unwrap();
        assert_eq!(raw_output, expected);
    }

    #[test]
    fn lz4_hadoop_rejects_mismatched_size_and_corrupt_frames() {
        let mut codecs = Codecs::new();
        let plain = [9_u8; 64];
        let framed = lz4_hadoop_frame(&[&[&plain]]);
        let mut too_large = vec![0_u8; 65];
        assert_eq!(
            codecs.decompress(Codec::Lz4, &framed, &mut too_large),
            Err(PageError::DecompressedSize {
                expected: 65,
                found: 64,
            })
        );
        let mut too_small = vec![0_u8; 63];
        assert_eq!(
            codecs.decompress(Codec::Lz4, &framed, &mut too_small),
            Err(PageError::DecompressedSize {
                expected: 63,
                found: 64,
            })
        );
        // Empty, truncated header, zero-length compressed block for non-zero chunk, and
        // trailing garbage.
        let zero_block = [0, 0, 0, 16, 0, 0, 0, 0];
        let mut trailing = framed.clone();
        trailing.push(0xFF);
        for bad in [&[][..], &[0, 0, 0][..], &zero_block[..], &trailing[..]] {
            let mut out = vec![0_u8; 64];
            assert_eq!(
                codecs.decompress(Codec::Lz4, bad, &mut out),
                Err(PageError::Decompression {
                    codec: CompressionCodec::Lz4,
                })
            );
        }
    }

    #[test]
    fn zstd_round_trips_across_levels_payloads_and_concatenated_frames() {
        let mut codecs = Codecs::new();
        for level in [-3, 1, 3, 9] {
            for plain in test_payloads() {
                let compressed = zstd::bulk::compress(&plain, level).unwrap();
                let mut output = vec![0xAA_u8; plain.len()];
                codecs
                    .decompress(Codec::Zstd, &compressed, &mut output)
                    .unwrap();
                assert_eq!(output, plain);
            }
        }
        // Concatenated frames (valid Zstd stream).
        let mut multi = zstd::bulk::compress(b"first ", 1).unwrap();
        multi.extend_from_slice(&zstd::bulk::compress(b"second", 3).unwrap());
        let mut output = [0_u8; 12];
        codecs.decompress(Codec::Zstd, &multi, &mut output).unwrap();
        assert_eq!(&output, b"first second");
    }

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

    proptest! {
        /// Arbitrary untrusted bytes never panic any codec.
        #[test]
        fn untrusted_bytes_never_panic_codecs(
            input in prop::collection::vec(any::<u8>(), 0..256),
            expected_size in 0_usize..256,
        ) {
            let mut codecs = Codecs::new();
            let mut output = vec![0_u8; expected_size];
            for codec in [Codec::Snappy, Codec::Lz4, Codec::Zstd, Codec::Lz4Raw] {
                let _ = codecs.decompress(codec, &input, &mut output);
            }
        }
    }
}
