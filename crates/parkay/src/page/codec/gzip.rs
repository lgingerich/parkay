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

/// Finds the exact end offset `E_real` of the gzip member at the front of `src` when
/// its 8-byte `trailer` appears more than once in the member body.
///
/// Because `libdeflate` stops reading at `E_real`, decompressing `&src[..end]` returns
/// `Ok(member_out.len())` if and only if `end >= E_real`. That monotonicity lets binary
/// search locate `E_real` in `O(log K)` probes with zero heap allocation and no
/// quadratic blowup on repeated fake trailers.
fn find_gzip_member_end_slow(
    inflater: &mut libdeflater::Decompressor,
    src: &[u8],
    first_end: usize,
    second_start: usize,
    trailer: [u8; 8],
    member_out: &mut [u8],
) -> Option<usize> {
    const MAX_STACK_CANDIDATES: usize = 64;
    let produced = member_out.len();
    // Common multi-member case (for example, repeated empty or identical members):
    // the first occurrence of `trailer` is already `E_real`, so a single probe confirms
    // it without scanning the rest of `src`.
    if inflater.gzip_decompress(&src[..first_end], member_out) == Ok(produced) {
        return Some(first_end);
    }

    // `first_end` failed, so `member_out` may now hold partial bytes and `E_real` lies
    // strictly after `first_end`. Collect remaining candidate end offsets on the stack;
    // if more than 64 match, fall back to binary searching byte offsets directly so
    // adversarial inputs never heap-allocate.
    let mut candidates = [0_usize; MAX_STACK_CANDIDATES];
    let mut candidate_count = 0_usize;
    let mut cursor = second_start;
    let mut overflowed = false;
    // Bounded: `cursor` strictly increases below `src.len()`, and the loop stops after
    // at most `MAX_STACK_CANDIDATES` matches.
    loop {
        if candidate_count == MAX_STACK_CANDIDATES {
            overflowed = true;
            break;
        }
        candidates[candidate_count] = cursor + 8;
        candidate_count += 1;
        let Some(next_rel) = src[cursor + 1..]
            .windows(8)
            .position(|window| window == trailer)
        else {
            break;
        };
        cursor += 1 + next_rel;
    }

    let mut last_probe_succeeded = false;
    let member_end = if overflowed {
        let mut lo = candidates[0];
        let mut hi = src.len();
        // Bounded: each step halves `hi - lo`.
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if inflater.gzip_decompress(&src[..mid], member_out) == Ok(produced) {
                hi = mid;
                last_probe_succeeded = true;
            } else {
                lo = mid + 1;
                last_probe_succeeded = false;
            }
        }
        lo
    } else {
        let mut lo = 0_usize;
        let mut hi = candidate_count - 1;
        // Bounded: each step halves `hi - lo`.
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let end = candidates[mid];
            if inflater.gzip_decompress(&src[..end], member_out) == Ok(produced) {
                hi = mid;
                last_probe_succeeded = true;
            } else {
                lo = mid + 1;
                last_probe_succeeded = false;
            }
        }
        candidates[lo]
    };

    // If the last probe failed (or only one candidate remained so no probe ran after
    // `first_end` failed), re-inflate `&src[..member_end]` so `member_out` is restored
    // to the exact original decompressed bytes and `member_end` is verified.
    if !last_probe_succeeded
        && inflater.gzip_decompress(&src[..member_end], member_out) != Ok(produced)
    {
        return None;
    }
    debug_assert_eq!(
        src.get(member_end - 8..member_end),
        Some(trailer.as_slice())
    );
    Some(member_end)
}

/// The bytes after the gzip member at the front of `src`, which decompressed into
/// `member_out` with CRC-32 `member_crc`. Returns `None` if the member is followed by
/// anything but end-of-input or another member's magic bytes.
///
/// Note: `libdeflater` does not report how many input bytes a member consumed
/// (`libdeflate_gzip_decompress_ex` does, but only via `unsafe`), so the fast path
/// scans for the member's 8-byte `[crc32][isize]` trailer. When that trailer is unique
/// in the member body, it is guaranteed to be the member's true end with zero extra
/// decompression; when it repeats (for example, embedded in a stored block or trailing
/// garbage), binary search over prefix decompressions locates the exact member end.
fn skip_gzip_member<'a>(
    inflater: &mut libdeflater::Decompressor,
    src: &'a [u8],
    member_out: &mut [u8],
    member_crc: u32,
) -> Option<&'a [u8]> {
    // A trailer ends with the member's size modulo 2^32: its low 32 bits.
    let member_size = (member_out.len() as u64 & 0xFFFF_FFFF) as u32;
    let mut trailer = [0_u8; 8];
    trailer[..4].copy_from_slice(&member_crc.to_le_bytes());
    trailer[4..].copy_from_slice(&member_size.to_le_bytes());
    // Skip past the full RFC 1952 header (including optional fields) plus the minimum
    // 2-byte DEFLATE stream before scanning for the 8-byte trailer.
    let body_start = gzip_header_len(src)?.checked_add(2)?;
    let body = src.get(body_start..)?;
    let first = body.windows(8).position(|window| window == trailer)?;
    let first_end = body_start + first + 8;
    let member_end = match body[first + 1..]
        .windows(8)
        .position(|window| window == trailer)
    {
        None => first_end,
        Some(second_rel) => {
            let second_start = body_start + first + 1 + second_rel;
            find_gzip_member_end_slow(inflater, src, first_end, second_start, trailer, member_out)?
        }
    };
    let rest = src.get(member_end..)?;
    (rest.is_empty() || rest.starts_with(&GZIP_MAGIC)).then_some(rest)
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
        let member_start = written;
        written += produced;
        let member_out = &mut output[member_start..written];
        let member_crc = crc32fast::hash(member_out);
        // Always advance past the member's true 8-byte `[crc32][isize]` trailer and
        // validate until `rest` is empty so trailing garbage or trailing corrupted/empty
        // members are never silently accepted.
        let Some(rest) = skip_gzip_member(inflater, src, member_out, member_crc) else {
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

    /// Computes 4 little-endian patch bytes such that `crc32fast::hash(&[prefix, patch])`
    /// equals `target_crc` (IEEE 802.3 CRC-32 polynomial `0xEDB8_8320`).
    fn forge_crc32_suffix(prefix: &[u8], target_crc: u32) -> [u8; 4] {
        const POLY: u32 = 0xEDB8_8320;
        let state_after_prefix = crc32fast::hash(prefix) ^ 0xFFFF_FFFF;
        let mut pre_shift = target_crc ^ 0xFFFF_FFFF;
        for _ in 0..32 {
            if pre_shift & 0x8000_0000 != 0 {
                pre_shift = ((pre_shift ^ POLY) << 1) | 1;
            } else {
                pre_shift <<= 1;
            }
        }
        (pre_shift ^ state_after_prefix).to_le_bytes()
    }

    /// Wraps `plain` in a valid RFC 1952 single-member gzip stream using an uncompressed
    /// (stored) DEFLATE block so `plain` appears verbatim inside the member body.
    fn gzip_stored_member(plain: &[u8]) -> Vec<u8> {
        let len = u16::try_from(plain.len()).unwrap();
        let mut out = Vec::with_capacity(10 + 5 + plain.len() + 8);
        out.extend_from_slice(&[0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 3]);
        out.push(0x01); // BFINAL=1, BTYPE=00 (stored block)
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(plain);
        out.extend_from_slice(&crc32fast::hash(plain).to_le_bytes());
        out.extend_from_slice(&u32::try_from(plain.len()).unwrap().to_le_bytes());
        out
    }

    #[test]
    fn gzip_handles_embedded_fake_trailers_and_rejects_forged_differentials() {
        let mut codecs = Codecs::new();
        let failed = Err(PageError::Decompression {
            codec: CompressionCodec::Gzip,
        });

        // (a) Valid RFC 1952 single-member stored-block gzip stream whose 14-byte payload
        // embeds `[0, 0, 0, 0][14_u32_le][0x1F, 0x8B]` and forges CRC-32 == 0 so the
        // member's own trailer + next-member magic appears verbatim inside its body.
        let mut payload14 = Vec::with_capacity(14);
        payload14.extend_from_slice(&0_u32.to_le_bytes());
        payload14.extend_from_slice(&14_u32.to_le_bytes());
        payload14.extend_from_slice(&GZIP_MAGIC);
        let patch14 = forge_crc32_suffix(&payload14, 0);
        payload14.extend_from_slice(&patch14);
        assert_eq!(payload14.len(), 14);
        assert_eq!(crc32fast::hash(&payload14), 0);

        let stored_single = gzip_stored_member(&payload14);
        let mut out14 = [0_u8; 14];
        codecs
            .decompress(Codec::Gzip, &stored_single, &mut out14)
            .unwrap();
        assert_eq!(&out14[..], &payload14[..]);

        // (b) Forged parser-differential stream: a 64-byte stored member embeds its own
        // trailer `[0, 64]` followed by a second gzip header whose FEXTRA spans the rest
        // of member 1 and member 1's real trailer into a trailing raw DEFLATE stream for
        // a second 64-byte payload. Must be rejected rather than returning 128 bytes.
        let mut forged_p1 = Vec::with_capacity(64);
        forged_p1.extend_from_slice(&0_u32.to_le_bytes());
        forged_p1.extend_from_slice(&64_u32.to_le_bytes());
        // Embedded forged member 2 header (10 bytes + 2-byte XLEN = 52 covering the
        // remaining 44 bytes of `forged_p1` plus member 1's 8-byte real trailer).
        forged_p1.extend_from_slice(&[0x1F, 0x8B, 8, GZIP_FLAG_EXTRA, 0, 0, 0, 0, 0, 3]);
        forged_p1.extend_from_slice(&52_u16.to_le_bytes());
        forged_p1.resize(60, 0);
        let patch64 = forge_crc32_suffix(&forged_p1, 0);
        forged_p1.extend_from_slice(&patch64);
        assert_eq!(forged_p1.len(), 64);
        assert_eq!(crc32fast::hash(&forged_p1), 0);

        let member2_full = gzip_compress(&[0x42_u8; 64]);
        let mut forged_stream = gzip_stored_member(&forged_p1);
        forged_stream.extend_from_slice(&member2_full[10..]);
        let mut out128 = [0_u8; 128];
        assert_eq!(
            codecs.decompress(Codec::Gzip, &forged_stream, &mut out128),
            failed
        );

        // (c) Valid member followed by trailing garbage ending with a copy of `trailer_1`
        // (both with arbitrary garbage and with `GZIP_MAGIC`-prefixed garbage).
        let plain64 = [5_u8; 64];
        let member1 = gzip_compress(&plain64);
        let trailer1 = &member1[member1.len() - 8..];
        for garbage in [&[0xDE, 0xAD][..], &[0x1F, 0x8B, 0xDE, 0xAD][..]] {
            let mut trailing_fake = member1.clone();
            trailing_fake.extend_from_slice(garbage);
            trailing_fake.extend_from_slice(trailer1);
            let mut out64 = [0_u8; 64];
            assert_eq!(
                codecs.decompress(Codec::Gzip, &trailing_fake, &mut out64),
                failed
            );
        }

        // (d) Valid multi-member stream where member 1 contains an embedded copy of its
        // own `[crc][size][1F 8B]` inside a stored block, followed by member 2.
        let part2 = b"member-two";
        let mut multi_with_fake = stored_single;
        multi_with_fake.extend_from_slice(&gzip_compress(part2));
        let mut out24 = vec![0_u8; payload14.len() + part2.len()];
        codecs
            .decompress(Codec::Gzip, &multi_with_fake, &mut out24)
            .unwrap();
        assert_eq!(&out24[..payload14.len()], &payload14[..]);
        assert_eq!(&out24[payload14.len()..], part2);

        // (e) Stored-block member with >64 embedded copies of its own trailer to exercise
        // the byte-offset binary-search fallback with zero heap allocation.
        let repeat_count = 70_usize;
        let many_len = repeat_count * 8 + 4;
        let many_len_u32 = u32::try_from(many_len).unwrap();
        let mut many_payload = Vec::with_capacity(many_len);
        for _ in 0..repeat_count {
            many_payload.extend_from_slice(&0_u32.to_le_bytes());
            many_payload.extend_from_slice(&many_len_u32.to_le_bytes());
        }
        let many_patch = forge_crc32_suffix(&many_payload, 0);
        many_payload.extend_from_slice(&many_patch);
        assert_eq!(many_payload.len(), many_len);
        assert_eq!(crc32fast::hash(&many_payload), 0);

        let many_stream = gzip_stored_member(&many_payload);
        let mut many_out = vec![0_u8; many_len];
        codecs
            .decompress(Codec::Gzip, &many_stream, &mut many_out)
            .unwrap();
        assert_eq!(many_out, many_payload);
    }
}
