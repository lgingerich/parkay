//! LZ4 page decompression: raw blocks (`LZ4_RAW`) and Hadoop framing (`LZ4`, with raw
//! block fallback for legacy writers).

use super::decompressed_size_error;
use super::hadoop::decompress_hadoop_with_raw_fallback;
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

/// `parquet-rs` encodes an empty LZ4 Hadoop block as `[0u32 BE][1u32 BE][0u8]`.
fn lz4_empty_block_ok(block: &[u8]) -> bool {
    block.is_empty() || block == [0]
}

pub(super) fn decompress_lz4_hadoop(input: &[u8], output: &mut [u8]) -> Result<(), PageError> {
    decompress_hadoop_with_raw_fallback(
        input,
        output,
        CompressionCodec::Lz4,
        lz4_empty_block_ok,
        decompress_lz4_block,
    )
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
    super::hadoop::hadoop_frame(chunks, lz4_raw_compress)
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

    #[test]
    fn lz4_hadoop_accepts_four_byte_empty_chunks_and_parquet_rs_empty_chunks() {
        let mut codecs = Codecs::new();

        // Standard Hadoop `BlockDecompressorStream` 4-byte empty chunk `[0, 0, 0, 0]`.
        codecs
            .decompress(Codec::Lz4, &[0, 0, 0, 0], &mut [])
            .unwrap();
        // Repeated 4-byte empty chunks.
        codecs
            .decompress(Codec::Lz4, &[0, 0, 0, 0, 0, 0, 0, 0], &mut [])
            .unwrap();
        // `parquet-rs` empty LZ4 Hadoop chunk `[0u32 BE][1u32 BE][0u8]`.
        codecs
            .decompress(Codec::Lz4, &[0, 0, 0, 0, 0, 0, 0, 1, 0], &mut [])
            .unwrap();

        // 4-byte empty chunk followed by a normal non-empty Hadoop chunk.
        let payload = [0x5A_u8; 64];
        let mut empty_then_chunk = vec![0, 0, 0, 0];
        empty_then_chunk.extend_from_slice(&lz4_hadoop_frame(&[&[&payload]]));
        let mut out = [0_u8; 64];
        codecs
            .decompress(Codec::Lz4, &empty_then_chunk, &mut out)
            .unwrap();
        assert_eq!(out, payload);

        // 4-byte empty chunk followed by a 1-byte chunk: the bytes immediately after
        // `[0, 0, 0, 0]` start with `[0, 0, 0, 1, 0, ...]` (`chunk_uncompressed = 1`,
        // high byte of `block_len`), so it must not be misparsed as a `parquet-rs`
        // empty sub-block.
        let mut empty_then_one = vec![0, 0, 0, 0];
        empty_then_one.extend_from_slice(&lz4_hadoop_frame(&[&[b"A"]]));
        let mut one_out = [0_u8; 1];
        codecs
            .decompress(Codec::Lz4, &empty_then_one, &mut one_out)
            .unwrap();
        assert_eq!(&one_out, b"A");

        // Size mismatch on a valid 4-byte empty chunk reports `DecompressedSize`.
        let mut nonempty = [0_u8; 4];
        assert_eq!(
            codecs.decompress(Codec::Lz4, &[0, 0, 0, 0], &mut nonempty),
            Err(PageError::DecompressedSize {
                expected: 4,
                found: 0,
            })
        );

        // Trailing garbage after a 4-byte empty chunk is still rejected.
        assert_eq!(
            codecs.decompress(Codec::Lz4, &[0, 0, 0, 0, 0xFF], &mut []),
            Err(PageError::Decompression {
                codec: CompressionCodec::Lz4,
            })
        );
    }
}
