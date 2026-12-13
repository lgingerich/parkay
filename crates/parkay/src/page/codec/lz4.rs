//! LZ4 page decompression: raw blocks (`LZ4_RAW`) and Hadoop framing (`LZ4`, with raw
//! block fallback for legacy writers).

use super::decompressed_size_error;
use crate::errors::PageError;
use crate::types::CompressionCodec;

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

pub(super) fn decompress_lz4_raw(
    input: &[u8],
    output: &mut [u8],
    codec: CompressionCodec,
) -> Result<(), PageError> {
    // No separate `input.is_empty()` check: `LZ4_decompress_safe` rejects `srcSize == 0`.
    match decompress_lz4_block(input, output) {
        Some(written) if written == output.len() => Ok(()),
        Some(written) => Err(decompressed_size_error(output.len(), written as u64)),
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

pub(super) fn decompress_lz4_hadoop(input: &[u8], output: &mut [u8]) -> Result<(), PageError> {
    match try_decompress_hadoop(input, output) {
        Ok(()) => Ok(()),
        Err(HadoopError::DecompressedSize { found }) => {
            Err(decompressed_size_error(output.len(), found))
        }
        Err(HadoopError::Oversized { declared }) => {
            // Legacy writers stored raw LZ4 blocks under `CompressionCodec::Lz4`.
            if decompress_lz4_raw(input, output, CompressionCodec::Lz4).is_ok() {
                return Ok(());
            }
            Err(decompressed_size_error(output.len(), declared))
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

#[cfg(test)]
pub(super) fn lz4_raw_compress(plain: &[u8]) -> Vec<u8> {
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

#[cfg(test)]
pub(super) fn lz4_hadoop_frame(chunks: &[&[&[u8]]]) -> Vec<u8> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::codec::{Codec, Codecs};

    #[test]
    fn lz4_raw_rejects_bad_size_or_input() {
        let mut codecs = Codecs::new();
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
    fn lz4_hadoop_round_trips_multi_chunk_multi_subblock_and_legacy_raw() {
        let mut codecs = Codecs::new();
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
}
