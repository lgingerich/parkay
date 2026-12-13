//! Gzip page decompression (RFC 1952, single or concatenated members).

use super::decompressed_size_error;
use crate::errors::PageError;
use crate::types::CompressionCodec;

/// The first two bytes of every gzip member.
const GZIP_MAGIC: [u8; 2] = [0x1F, 0x8B];

/// The header flags of a gzip member (RFC 1952, section 2.3.1).
const GZIP_FLAG_HEADER_CRC: u8 = 0x02;
const GZIP_FLAG_EXTRA: u8 = 0x04;
const GZIP_FLAG_NAME: u8 = 0x08;
const GZIP_FLAG_COMMENT: u8 = 0x10;

/// Returns the byte length of the gzip member header starting `src` (RFC 1952, §2.3.1),
/// skipping any optional `FEXTRA`, `FNAME`, `FCOMMENT`, and `FHCRC` fields so a trailer
/// scan never matches bytes inside the header itself.
fn gzip_header_len(src: &[u8]) -> Option<usize> {
    let flags = *src.get(3)?;
    let mut pos = 10_usize;
    if src.len() < pos {
        return None;
    }
    if flags & GZIP_FLAG_EXTRA != 0 {
        let len_bytes: [u8; 2] = src.get(pos..pos + 2)?.try_into().ok()?;
        let xlen = usize::from(u16::from_le_bytes(len_bytes));
        pos = pos.checked_add(2)?.checked_add(xlen)?;
        if pos > src.len() {
            return None;
        }
    }
    if flags & GZIP_FLAG_NAME != 0 {
        let nul = src.get(pos..)?.iter().position(|&b| b == 0)?;
        pos = pos.checked_add(nul)?.checked_add(1)?;
    }
    if flags & GZIP_FLAG_COMMENT != 0 {
        let nul = src.get(pos..)?.iter().position(|&b| b == 0)?;
        pos = pos.checked_add(nul)?.checked_add(1)?;
    }
    if flags & GZIP_FLAG_HEADER_CRC != 0 {
        pos = pos.checked_add(2)?;
        if pos > src.len() {
            return None;
        }
    }
    Some(pos)
}

/// The bytes after the gzip member at the front of `src`, which decompressed to
/// `member_size` bytes (modulo 2^32) whose CRC-32 is `member_crc`. `None` if the member
/// is followed by anything but end-of-input or another member's magic bytes.
///
/// Note: `libdeflater` does not say how many bytes a member took (libdeflate's
/// `libdeflate_gzip_decompress_ex` does, but only through `unsafe` calls), so the
/// member's end is found by its trailer, which holds exactly these two values. The
/// eight bytes are known, and must be followed by the input's end or a member's magic,
/// so a match inside the member's own stream is a matter of chance at 2^-80 a byte.
/// Replace this search if `libdeflater` ever returns the size.
fn skip_gzip_member(src: &[u8], member_crc: u32, member_size: u32) -> Option<&[u8]> {
    let mut trailer = [0_u8; 8];
    trailer[..4].copy_from_slice(&member_crc.to_le_bytes());
    trailer[4..].copy_from_slice(&member_size.to_le_bytes());
    // Skip past the full RFC 1952 header (including optional fields) plus the minimum
    // 2-byte DEFLATE stream before scanning for the 8-byte trailer.
    let body_start = gzip_header_len(src)?.checked_add(2)?;
    let body = src.get(body_start..)?;
    body.windows(8).enumerate().find_map(|(index, window)| {
        let rest = &body[index + 8..];
        (window == trailer && (rest.is_empty() || rest.starts_with(&GZIP_MAGIC))).then_some(rest)
    })
}

/// Decompresses the gzip members of `input` into `output`.
pub(super) fn decompress_gzip(
    inflater: &mut libdeflater::Decompressor,
    input: &[u8],
    output: &mut [u8],
) -> Result<(), PageError> {
    let failed = PageError::Decompression {
        codec: CompressionCodec::Gzip,
    };
    let mut src = input;
    let mut written = 0_usize;
    // Bounded: every pass consumes a member of at least 20 bytes from `src`.
    loop {
        // libdeflate reads the member at the front of `src` and ignores what follows
        // it. It checks the member's CRC-32 and size against its trailer, and fails
        // when the member is malformed, cut short, or larger than the output left. A
        // member states its size only in its trailer, which cannot be found without
        // inflating up to it, so a page larger than `output` is only known not to fit.
        let Ok(produced) = inflater.gzip_decompress(src, &mut output[written..]) else {
            return Err(failed);
        };
        let member = &output[written..written + produced];
        written += produced;
        // A trailer ends with the member's size modulo 2^32: its low 32 bits.
        let member_size = (produced as u64 & 0xFFFF_FFFF) as u32;
        // Always advance past the full 8-byte `[crc32][isize]` trailer and validate
        // until `rest` is empty so trailing garbage or trailing corrupted/empty members
        // are never silently accepted.
        let Some(rest) = skip_gzip_member(src, crc32fast::hash(member), member_size) else {
            return Err(failed);
        };
        if rest.is_empty() {
            break;
        }
        src = rest;
    }
    if written == output.len() {
        Ok(())
    } else {
        Err(decompressed_size_error(output.len(), written as u64))
    }
}

#[cfg(test)]
pub(super) fn gzip_compress(plain: &[u8]) -> Vec<u8> {
    let mut compressor = libdeflater::Compressor::new(libdeflater::CompressionLvl::default());
    let mut member = vec![0_u8; compressor.gzip_compress_bound(plain.len())];
    let size = compressor.gzip_compress(plain, &mut member).unwrap();
    member.truncate(size);
    member
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::codec::{Codec, Codecs};

    /// A gzip member holding `plain`, with every optional header field `flags` asks for.
    fn gzip_member_with_header(plain: &[u8], flags: u8) -> Vec<u8> {
        let simple = gzip_compress(plain);
        let mut member = simple[..10].to_vec();
        member[3] = flags;
        if flags & GZIP_FLAG_EXTRA != 0 {
            member.extend_from_slice(&[3, 0, b'x', b'y', b'z']);
        }
        if flags & GZIP_FLAG_NAME != 0 {
            member.extend_from_slice(b"page.bin\0");
        }
        if flags & GZIP_FLAG_COMMENT != 0 {
            member.extend_from_slice(b"a comment\0");
        }
        if flags & GZIP_FLAG_HEADER_CRC != 0 {
            let crc = crc32fast::hash(&member).to_le_bytes();
            member.extend_from_slice(&crc[..2]);
        }
        member.extend_from_slice(&simple[10..]);
        member
    }

    #[test]
    fn gzip_reads_concatenated_members_and_every_header_field() {
        let mut codecs = Codecs::new();
        // Members back to back are one valid gzip file, which parquet-testing's
        // `concatenated_gzip_members.parquet` holds.
        let mut multi = gzip_compress(b"first ");
        multi.extend_from_slice(&gzip_compress(b""));
        multi.extend_from_slice(&gzip_compress(b"second"));
        let mut output = [0_u8; 12];
        codecs.decompress(Codec::Gzip, &multi, &mut output).unwrap();
        assert_eq!(&output, b"first second");
        // Members of one size, and empty members after the last byte.
        let mut equal = gzip_compress(b"abcdef");
        equal.extend_from_slice(&gzip_compress(b"ghijkl"));
        equal.extend_from_slice(&gzip_compress(b""));
        equal.extend_from_slice(&gzip_compress(b""));
        codecs.decompress(Codec::Gzip, &equal, &mut output).unwrap();
        assert_eq!(&output, b"abcdefghijkl");
        // Several members of the wrong total size, and bytes after the last of them.
        assert_eq!(
            codecs.decompress(Codec::Gzip, &multi, &mut [0_u8; 13]),
            Err(PageError::DecompressedSize {
                expected: 13,
                found: 12,
            })
        );
        multi.extend_from_slice(&[0xDE, 0xAD]);
        assert_eq!(
            codecs.decompress(Codec::Gzip, &multi, &mut output),
            Err(PageError::Decompression {
                codec: CompressionCodec::Gzip,
            })
        );

        let plain = [3_u8; 64];
        for flags in 0..32_u8 {
            let member = gzip_member_with_header(&plain, flags);
            let mut out = [0_u8; 64];
            codecs.decompress(Codec::Gzip, &member, &mut out).unwrap();
            assert_eq!(out, plain, "flags {flags:#04x}");
        }
    }

    #[test]
    fn gzip_skips_fextra_containing_fake_trailer_and_magic() {
        let mut codecs = Codecs::new();
        let part1 = b"hello ";
        let part2 = b"world!";
        let simple1 = gzip_compress(part1);
        let crc1 = crc32fast::hash(part1);
        let size1 = u32::try_from(part1.len()).unwrap();
        // Embed `[crc1][size1][0x1F, 0x8B]` inside the first member's FEXTRA field.
        let mut extra = Vec::with_capacity(10);
        extra.extend_from_slice(&crc1.to_le_bytes());
        extra.extend_from_slice(&size1.to_le_bytes());
        extra.extend_from_slice(&GZIP_MAGIC);
        let mut member1 = simple1[..10].to_vec();
        member1[3] = GZIP_FLAG_EXTRA;
        member1.extend_from_slice(&u16::try_from(extra.len()).unwrap().to_le_bytes());
        member1.extend_from_slice(&extra);
        member1.extend_from_slice(&simple1[10..]);
        let mut stream = member1;
        stream.extend_from_slice(&gzip_compress(part2));
        let mut out = [0_u8; 12];
        codecs.decompress(Codec::Gzip, &stream, &mut out).unwrap();
        assert_eq!(&out, b"hello world!");
    }

    #[test]
    fn gzip_rejects_trailing_garbage_and_corrupted_empty_members() {
        let mut codecs = Codecs::new();
        let failed = Err(PageError::Decompression {
            codec: CompressionCodec::Gzip,
        });

        // (a) Trailing garbage ending in `member_size.to_le_bytes()`.
        let plain = [5_u8; 64];
        let mut trailing_with_size = gzip_compress(&plain);
        trailing_with_size.extend_from_slice(&[0xDE, 0xAD]);
        trailing_with_size.extend_from_slice(&64_u32.to_le_bytes());
        let mut out = [0_u8; 64];
        assert_eq!(
            codecs.decompress(Codec::Gzip, &trailing_with_size, &mut out),
            failed
        );

        // (b) Trailing corrupted bytes ending in `[0, 0, 0, 0]` after an empty member.
        let mut trailing_after_empty = gzip_compress(b"hello!");
        trailing_after_empty.extend_from_slice(&gzip_compress(b""));
        trailing_after_empty.extend_from_slice(&[0xBA, 0xAD, 0, 0, 0, 0]);
        let mut small_out = [0_u8; 6];
        assert_eq!(
            codecs.decompress(Codec::Gzip, &trailing_after_empty, &mut small_out),
            failed
        );

        // (c) Valid concatenated members ending with an empty member.
        let mut valid_with_empty = gzip_compress(b"hel");
        valid_with_empty.extend_from_slice(&gzip_compress(b"lo!"));
        valid_with_empty.extend_from_slice(&gzip_compress(b""));
        codecs
            .decompress(Codec::Gzip, &valid_with_empty, &mut small_out)
            .unwrap();
        assert_eq!(&small_out, b"hello!");

        // (d) Corrupted trailing empty member (valid magic, bad CRC in 2nd empty member).
        let mut corrupt_empty = gzip_compress(b"");
        let len = corrupt_empty.len();
        corrupt_empty[len - 8] ^= 1;
        let mut stream_with_corrupt_empty = gzip_compress(b"hello!");
        stream_with_corrupt_empty.extend_from_slice(&gzip_compress(b""));
        stream_with_corrupt_empty.extend_from_slice(&corrupt_empty);
        assert_eq!(
            codecs.decompress(Codec::Gzip, &stream_with_corrupt_empty, &mut small_out),
            failed
        );
    }

    #[test]
    fn gzip_rejects_size_mismatch_and_corrupt_input_and_recovers() {
        let mut codecs = Codecs::new();
        let plain = [5_u8; 64];
        let compressed = gzip_compress(&plain);
        let mut too_large = vec![0_u8; 65];
        assert_eq!(
            codecs.decompress(Codec::Gzip, &compressed, &mut too_large),
            Err(PageError::DecompressedSize {
                expected: 65,
                found: 64,
            })
        );
        let mut too_small = vec![0_u8; 63];
        assert_eq!(
            codecs.decompress(Codec::Gzip, &compressed, &mut too_small),
            Err(PageError::Decompression {
                codec: CompressionCodec::Gzip,
            })
        );
        let end = compressed.len();
        let mut bad_magic = compressed.clone();
        bad_magic[1] = 0x8C;
        let mut bad_method = compressed.clone();
        bad_method[2] = 7;
        let mut reserved_flag = compressed.clone();
        reserved_flag[3] = 0x20;
        let mut bad_header_crc = gzip_member_with_header(&plain, GZIP_FLAG_HEADER_CRC);
        bad_header_crc[10] ^= 1;
        let mut bad_crc = compressed.clone();
        bad_crc[end - 8] ^= 1;
        let mut bad_size = compressed.clone();
        bad_size[end - 4] ^= 1;
        let mut trailing = compressed.clone();
        trailing.extend_from_slice(&[0xDE, 0xAD]);
        let unterminated_name = [0x1F, 0x8B, 8, GZIP_FLAG_NAME, 0, 0, 0, 0, 0, 3, b'a'];
        for bad in [
            &[][..],
            &compressed[..9],
            &compressed[..end - 1],
            &compressed[..end - 9],
            &bad_magic[..],
            &bad_method[..],
            &reserved_flag[..],
            &bad_crc[..],
            &bad_size[..],
            &trailing[..],
            &unterminated_name[..],
        ] {
            let mut out = vec![0_u8; 64];
            assert_eq!(
                codecs.decompress(Codec::Gzip, bad, &mut out),
                Err(PageError::Decompression {
                    codec: CompressionCodec::Gzip,
                }),
                "{bad:02x?}"
            );
        }
        // The inflater stays usable after errors.
        let mut out = vec![0_u8; 64];
        codecs
            .decompress(Codec::Gzip, &compressed, &mut out)
            .unwrap();
        assert_eq!(out, plain);
        // libdeflate passes over the optional header checksum without checking it. The
        // data's own checksum is still checked.
        codecs
            .decompress(Codec::Gzip, &bad_header_crc, &mut out)
            .unwrap();
        assert_eq!(out, plain);
    }
}
