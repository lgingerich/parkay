//! Decompressing a page's bytes: one interface over every codec, so a codec's crate can
//! be changed without touching what calls it.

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
}

impl Codec {
    /// The codec for a chunk's [`CompressionCodec`], or `None` for one that is not read
    /// yet.
    pub(crate) const fn of(codec: CompressionCodec) -> Option<Self> {
        match codec {
            CompressionCodec::Uncompressed => Some(Self::Uncompressed),
            CompressionCodec::Snappy => Some(Self::Snappy),
            CompressionCodec::Gzip
            | CompressionCodec::Lzo
            | CompressionCodec::Brotli
            | CompressionCodec::Lz4
            | CompressionCodec::Zstd
            | CompressionCodec::Lz4Raw => None,
        }
    }

    /// The name the footer gives this codec, for an error.
    const fn name(self) -> CompressionCodec {
        match self {
            Self::Uncompressed => CompressionCodec::Uncompressed,
            Self::Snappy => CompressionCodec::Snappy,
        }
    }
}

/// The decompressors' reusable state.
///
/// Keep one and pass it to every read: it is shared by all the columns a caller reads
/// one after another, and a caller reading on several threads keeps one for each.
#[derive(Debug, Default)]
pub struct Codecs {
    snappy: snap::raw::Decoder,
}

impl Codecs {
    /// Decompressors that have decompressed nothing yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decompresses `input` into `output`, which must be exactly the size the page's
    /// header gives for the decompressed page.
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
        let failed = PageError::Decompression {
            codec: codec.name(),
        };
        match codec {
            Codec::Uncompressed => {
                debug_assert!(false, "an uncompressed page is read in place");
                Err(failed)
            }
            Codec::Snappy => {
                // `snap::raw::decompress_len` returns `Ok(0)` for an empty slice, even
                // though a valid Snappy block always starts with its length varint.
                if input.is_empty() {
                    return Err(failed);
                }
                // The block states its decompressed size up front, so a block of another
                // size than the header promised is refused before anything is written.
                let Ok(found) = snap::raw::decompress_len(input) else {
                    return Err(failed);
                };
                if found != output.len() {
                    return Err(PageError::DecompressedSize {
                        expected: u32::try_from(output.len()).unwrap_or(u32::MAX),
                        found: found as u64,
                    });
                }
                match self.snappy.decompress(input, output) {
                    Ok(written) if written == output.len() => Ok(()),
                    Ok(_) | Err(_) => Err(failed),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codec_of_maps_every_compression_codec() {
        assert_eq!(
            Codec::of(CompressionCodec::Uncompressed),
            Some(Codec::Uncompressed)
        );
        assert_eq!(Codec::of(CompressionCodec::Snappy), Some(Codec::Snappy));
        for unsupported in [
            CompressionCodec::Gzip,
            CompressionCodec::Lzo,
            CompressionCodec::Brotli,
            CompressionCodec::Lz4,
            CompressionCodec::Zstd,
            CompressionCodec::Lz4Raw,
        ] {
            assert_eq!(Codec::of(unsupported), None, "{unsupported:?}");
        }
    }

    #[test]
    fn snappy_round_trips_empty_compressible_and_incompressible_blocks() {
        let mut encoder = snap::raw::Encoder::new();
        let mut codecs = Codecs::new();
        let repeated = vec![0x42_u8; 4096];
        let varied: Vec<u8> = (0..1024_u32)
            .flat_map(|index| index.wrapping_mul(2_654_435_761).to_le_bytes())
            .collect();
        for plain in [&[][..], &repeated[..], &varied[..]] {
            let compressed = encoder.compress_vec(plain).unwrap();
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
        // Empty input and truncated varint header.
        for bad in [&[][..], &[0x80][..], &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF][..]] {
            assert_eq!(
                codecs.decompress(Codec::Snappy, bad, &mut output),
                Err(PageError::Decompression {
                    codec: CompressionCodec::Snappy,
                })
            );
        }
        // Header claims 16 bytes, matching `output.len()`, but the payload ends early.
        let truncated_body = [16_u8, 0x00, 0x01];
        assert_eq!(
            codecs.decompress(Codec::Snappy, &truncated_body, &mut output),
            Err(PageError::Decompression {
                codec: CompressionCodec::Snappy,
            })
        );
        // Header claims 16 bytes, followed by a back-reference copy before any literal.
        let bad_copy = [16_u8, 0x01, 0x01];
        assert_eq!(
            codecs.decompress(Codec::Snappy, &bad_copy, &mut output),
            Err(PageError::Decompression {
                codec: CompressionCodec::Snappy,
            })
        );
    }
}
