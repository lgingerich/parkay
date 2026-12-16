//! Hadoop `BlockCompressorStream` / `BlockDecompressorStream` framing shared by the
//! Hadoop-framed `LZ4` and `LZO` Parquet codecs.
//!
//! Wire layout: one or more chunks back to back, each starting with a 4-byte big-endian
//! uncompressed chunk length followed by one or more sub-blocks of `[u32 BE compressed
//! length][compressed bytes]` whose decompressed sizes sum to that chunk length.

use super::decompressed_size_error;
use crate::errors::PageError;
use crate::types::CompressionCodec;

/// Failure modes of the Hadoop block framing parser, distinguished so a structurally
/// valid frame with the wrong size reports [`PageError::DecompressedSize`] while
/// non-Hadoop bytes fall back to raw block decompression.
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

fn try_decompress_hadoop(
    input: &[u8],
    output: &mut [u8],
    empty_block_ok: fn(&[u8]) -> bool,
    decompress_block: fn(&[u8], &mut [u8]) -> Option<usize>,
) -> Result<(), HadoopError> {
    if input.is_empty() {
        return Err(HadoopError::Malformed);
    }
    let mut src = input;
    let mut written = 0_usize;
    // Bounded: every pass consumes at least a 4-byte chunk length from `src`.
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
            // Standard Hadoop `BlockDecompressorStream` emits zero sub-blocks for a
            // 0-byte chunk (`[0, 0, 0, 0]`). However, `parquet-rs` (LZ4) and LZO empty
            // frames emit one trailing empty sub-block at EOF (`[0u32 BE][1u32 BE][0u8]`
            // or `[0u32 BE][3u32 BE][0x11, 0x00, 0x00]`). Only consume that sub-block
            // when it spans the rest of `src` so `[0, 0, 0, 0]` followed by a real
            // 1-byte chunk (`[0, 0, 0, 1][0, 0, 0, 2][..]`) is never misparsed.
            let mut probe = src;
            if let Some(block) = take_hadoop_block(&mut probe)
                && probe.is_empty()
                && empty_block_ok(block)
            {
                src = probe;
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
                decompress_block(block, &mut output[written..written + chunk_left])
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

/// Decompresses a Hadoop-framed block stream into `output`, falling back to raw-block
/// decompression when the input is not Hadoop-framed.
pub(super) fn decompress_hadoop_with_raw_fallback(
    input: &[u8],
    output: &mut [u8],
    codec: CompressionCodec,
    empty_block_ok: fn(&[u8]) -> bool,
    decompress_block: fn(&[u8], &mut [u8]) -> Option<usize>,
) -> Result<(), PageError> {
    match try_decompress_hadoop(input, output, empty_block_ok, decompress_block) {
        Ok(()) => Ok(()),
        Err(HadoopError::DecompressedSize { found }) => {
            Err(decompressed_size_error(output.len(), found))
        }
        Err(HadoopError::Oversized { declared }) => {
            if let Some(written) = decompress_block(input, output)
                && written == output.len()
            {
                return Ok(());
            }
            Err(decompressed_size_error(output.len(), declared))
        }
        Err(HadoopError::Malformed) => {
            if let Some(written) = decompress_block(input, output) {
                if written == output.len() {
                    return Ok(());
                }
                return Err(decompressed_size_error(output.len(), written as u64));
            }
            Err(PageError::Decompression { codec })
        }
    }
}

#[cfg(test)]
pub(super) fn hadoop_frame(chunks: &[&[&[u8]]], compress_block: fn(&[u8]) -> Vec<u8>) -> Vec<u8> {
    let mut out = Vec::new();
    for sub_blocks in chunks {
        let uncompressed: u32 = sub_blocks
            .iter()
            .map(|block| u32::try_from(block.len()).unwrap())
            .sum();
        out.extend_from_slice(&uncompressed.to_be_bytes());
        for block in *sub_blocks {
            let compressed = compress_block(block);
            out.extend_from_slice(&u32::try_from(compressed.len()).unwrap().to_be_bytes());
            out.extend_from_slice(&compressed);
        }
    }
    out
}
