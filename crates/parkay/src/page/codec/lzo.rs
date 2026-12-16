//! LZO (`LZO1X`) page decompression: Hadoop `LzoCodec` block framing with raw `LZO1X`
//! block fallback.

use super::hadoop::decompress_hadoop_with_raw_fallback;
use crate::errors::PageError;
use crate::types::CompressionCodec;

/// Canonical 3-byte `LZO1X` EOF marker representing an empty block.
const LZO1X_EMPTY_BLOCK: [u8; 3] = [0x11, 0x00, 0x00];

fn decompress_lzo_block(input: &[u8], output: &mut [u8]) -> Option<usize> {
    // `lzokay::decompress::decompress` is pure safe Rust with full bounds checks on
    // `input`, `output`, and lookbehind distances, and rejects trailing unconsumed bytes.
    lzokay::decompress::decompress(input, output).ok()
}

fn lzo_empty_block_ok(block: &[u8]) -> bool {
    block.is_empty() || block == LZO1X_EMPTY_BLOCK
}

pub(super) fn decompress_lzo(input: &[u8], output: &mut [u8]) -> Result<(), PageError> {
    decompress_hadoop_with_raw_fallback(
        input,
        output,
        CompressionCodec::Lzo,
        lzo_empty_block_ok,
        decompress_lzo_block,
        true,
    )
}

#[cfg(test)]
pub(super) fn lzo_raw_compress(plain: &[u8]) -> Vec<u8> {
    if plain.is_empty() {
        return LZO1X_EMPTY_BLOCK.to_vec();
    }
    lzokay::compress::compress(plain).unwrap()
}

#[cfg(test)]
pub(super) fn lzo_hadoop_frame(chunks: &[&[&[u8]]]) -> Vec<u8> {
    super::hadoop::hadoop_frame(chunks, lzo_raw_compress)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::codec::{Codec, Codecs};

    #[test]
    fn lzo_round_trips_multi_chunk_multi_subblock_and_raw() {
        let mut codecs = Codecs::new();
        let part_a = vec![1_u8; 300];
        let part_b = vec![2_u8; 200];
        let part_c = vec![3_u8; 50];
        let framed = lzo_hadoop_frame(&[&[&part_a, &part_b], &[&part_c]]);
        let mut expected = Vec::new();
        expected.extend_from_slice(&part_a);
        expected.extend_from_slice(&part_b);
        expected.extend_from_slice(&part_c);
        let mut output = vec![0_u8; expected.len()];
        codecs.decompress(Codec::Lzo, &framed, &mut output).unwrap();
        assert_eq!(output, expected);

        // Raw LZO1X block without Hadoop framing.
        let raw = lzo_raw_compress(&expected);
        let mut raw_output = vec![0_u8; expected.len()];
        codecs
            .decompress(Codec::Lzo, &raw, &mut raw_output)
            .unwrap();
        assert_eq!(raw_output, expected);

        // Empty page in both Hadoop-framed and raw LZO1X forms.
        let empty_framed = lzo_hadoop_frame(&[&[&[]]]);
        codecs
            .decompress(Codec::Lzo, &empty_framed, &mut [])
            .unwrap();
        codecs
            .decompress(Codec::Lzo, &LZO1X_EMPTY_BLOCK, &mut [])
            .unwrap();
    }

    #[test]
    fn lzo_rejects_mismatched_size_and_corrupt_frames() {
        let mut codecs = Codecs::new();
        let plain = [9_u8; 64];

        // Hadoop-framed size mismatches.
        let framed = lzo_hadoop_frame(&[&[&plain]]);
        let mut too_large = vec![0_u8; 65];
        assert_eq!(
            codecs.decompress(Codec::Lzo, &framed, &mut too_large),
            Err(PageError::DecompressedSize {
                expected: 65,
                found: 64,
            })
        );
        let mut too_small = vec![0_u8; 63];
        assert_eq!(
            codecs.decompress(Codec::Lzo, &framed, &mut too_small),
            Err(PageError::DecompressedSize {
                expected: 63,
                found: 64,
            })
        );

        // Raw LZO1X size mismatches.
        let raw = lzo_raw_compress(&plain);
        let mut raw_too_large = vec![0_u8; 65];
        assert_eq!(
            codecs.decompress(Codec::Lzo, &raw, &mut raw_too_large),
            Err(PageError::DecompressedSize {
                expected: 65,
                found: 64,
            })
        );
        let mut raw_too_small = vec![0_u8; 63];
        assert_eq!(
            codecs.decompress(Codec::Lzo, &raw, &mut raw_too_small),
            Err(PageError::Decompression {
                codec: CompressionCodec::Lzo,
            })
        );

        // Empty, truncated header, zero-length compressed block for non-zero chunk,
        // trailing garbage, truncated LZO1X stream, and invalid lookbehind.
        let zero_block = [0, 0, 0, 16, 0, 0, 0, 0];
        let mut trailing_framed = framed.clone();
        trailing_framed.push(0xFF);
        let mut trailing_raw = raw.clone();
        trailing_raw.push(0xFF);
        let bad_lookbehind = [0x40_u8, 0x00, 0x11, 0x00, 0x00];
        for bad in [
            &[][..],
            &[0, 0, 0][..],
            &zero_block[..],
            &trailing_framed[..],
            &trailing_raw[..],
            &raw[..raw.len() - 1],
            &bad_lookbehind[..],
        ] {
            let mut out = vec![0_u8; 64];
            assert_eq!(
                codecs.decompress(Codec::Lzo, bad, &mut out),
                Err(PageError::Decompression {
                    codec: CompressionCodec::Lzo,
                })
            );
        }
    }
}
