//! Decompressing a page's bytes: one interface over every codec, so a codec's crate can
//! be changed without touching what calls it.

use std::fmt;

use crate::errors::PageError;
use crate::types::CompressionCodec;

/// The codecs a page can be decompressed with. A page stored as it is has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Codec {
    /// Snappy, as a raw block.
    Snappy,
    /// Gzip: one member or several back to back.
    Gzip,
    /// LZ4 in the older Hadoop framing (with raw-block fallback for legacy writers).
    Lz4,
    /// Brotli.
    Brotli,
    /// Zstandard.
    Zstd,
    /// LZ4 raw block format.
    Lz4Raw,
}

impl Codec {
    /// The codec for a chunk's [`CompressionCodec`]: `Ok(None)` for pages stored as they
    /// are, or `Err` with a codec that is not read yet.
    pub(crate) const fn of(codec: CompressionCodec) -> Result<Option<Self>, CompressionCodec> {
        match codec {
            CompressionCodec::Uncompressed => Ok(None),
            CompressionCodec::Snappy => Ok(Some(Self::Snappy)),
            CompressionCodec::Gzip => Ok(Some(Self::Gzip)),
            CompressionCodec::Lz4 => Ok(Some(Self::Lz4)),
            CompressionCodec::Brotli => Ok(Some(Self::Brotli)),
            CompressionCodec::Zstd => Ok(Some(Self::Zstd)),
            CompressionCodec::Lz4Raw => Ok(Some(Self::Lz4Raw)),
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
    snappy: snap::raw::Decoder,
    /// Lazily allocated so callers reading uncompressed, Snappy, or LZ4 chunks never
    /// allocate a Zstd decompression context.
    zstd: Option<zstd::zstd_safe::DCtx<'static>>,
    /// Lazily allocated, as the Zstd context is.
    gzip: Option<libdeflater::Decompressor>,
    brotli: BrotliBuffers,
}

/// The buffers the Brotli decoder asked for on earlier pages, kept so that it allocates
/// nothing once it has seen the largest page. Empty until a Brotli page is read.
///
/// Note: the buffers are never released, so `Codecs` keeps what the largest page needed:
/// at most the stream's window (16 MiB) and a few hundred KiB of tables.
#[derive(Default)]
struct BrotliBuffers {
    bytes: Vec<Vec<u8>>,
    words: Vec<Vec<u32>>,
    codes: Vec<Vec<brotli_decompressor::HuffmanCode>>,
}

impl fmt::Debug for Codecs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Codecs")
            .field("zstd_initialized", &self.zstd.is_some())
            .field("gzip_initialized", &self.gzip.is_some())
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
            Codec::Brotli => decompress_brotli(&mut self.brotli, input, output),
            Codec::Gzip => {
                let inflater = self.gzip.get_or_insert_with(libdeflater::Decompressor::new);
                decompress_gzip(inflater, input, output)
            }
            Codec::Zstd => {
                let decoder = self.zstd.get_or_insert_with(zstd::zstd_safe::DCtx::create);
                decompress_zstd(decoder, input, output)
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
/// is followed by anything but another member.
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
fn decompress_gzip(
    inflater: &mut libdeflater::Decompressor,
    input: &[u8],
    output: &mut [u8],
) -> Result<(), PageError> {
    let failed = PageError::Decompression {
        codec: CompressionCodec::Gzip,
    };
    let mut src = input;
    let mut written = 0_usize;
    // Bounded: every pass takes a member, of at least 18 bytes, from `src`.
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
        // Nearly every page is one member: it fills the output, and the input ends
        // with its size. Bytes after a member can only pass this check by ending with
        // that same size.
        if written == output.len() && src.last_chunk::<4>() == Some(&member_size.to_le_bytes()) {
            return Ok(());
        }
        // Otherwise the page is several members back to back (which is one valid gzip
        // file), the wrong size, or followed by other bytes.
        let Some(rest) = skip_gzip_member(src, crc32fast::hash(member), member_size) else {
            return Err(failed);
        };
        if rest.is_empty() {
            break;
        }
        src = rest;
    }
    Err(PageError::DecompressedSize {
        expected: u32::try_from(output.len()).unwrap_or(u32::MAX),
        found: written as u64,
    })
}

/// Lends the Brotli decoder buffers from earlier pages, and takes them back when its
/// state is dropped.
struct BrotliAllocator<'a, T>(&'a mut Vec<Vec<T>>);

/// A buffer lent to the Brotli decoder.
///
/// `buf.len()` tracks the initialized high-water mark so borrowing a smaller slice
/// never truncates the backing `Vec` and forces a later larger borrow to re-zero it.
struct BrotliBuffer<T> {
    buf: Vec<T>,
    len: usize,
}

impl<T> Default for BrotliBuffer<T> {
    fn default() -> Self {
        Self {
            buf: Vec::new(),
            len: 0,
        }
    }
}

impl<T> brotli_decompressor::SliceWrapper<T> for BrotliBuffer<T> {
    fn slice(&self) -> &[T] {
        &self.buf[..self.len]
    }
}

impl<T> brotli_decompressor::SliceWrapperMut<T> for BrotliBuffer<T> {
    fn slice_mut(&mut self) -> &mut [T] {
        &mut self.buf[..self.len]
    }
}

impl<T: Clone + Default> brotli_decompressor::Allocator<T> for BrotliAllocator<'_, T> {
    type AllocatedMemory = BrotliBuffer<T>;

    fn alloc_cell(&mut self, len: usize) -> BrotliBuffer<T> {
        if len == 0 {
            return BrotliBuffer::default();
        }
        // The smallest kept buffer that holds `len`, or else the largest, which grows.
        // The decoder holds a dozen or so buffers at once, so few are kept.
        let fitting = self
            .0
            .iter()
            .enumerate()
            .filter(|(_, buffer)| buffer.capacity() >= len)
            .min_by_key(|(_, buffer)| buffer.capacity());
        let chosen = fitting.or_else(|| {
            self.0
                .iter()
                .enumerate()
                .max_by_key(|(_, buffer)| buffer.capacity())
        });
        let mut buf = match chosen {
            Some((index, _)) => self.0.swap_remove(index),
            None => Vec::new(),
        };
        // Only what the buffer grows past its high-water mark is filled: the rest keeps
        // what an earlier page left there. The decoder, as the C one it is a port of,
        // writes what it later reads, and filling a ring buffer for every page costs more
        // than decoding an incompressible page into it.
        if buf.len() < len {
            buf.resize(len, T::default());
        }
        debug_assert!(buf.len() >= len);
        BrotliBuffer { buf, len }
    }

    fn free_cell(&mut self, data: BrotliBuffer<T>) {
        if data.buf.capacity() != 0 {
            self.0.push(data.buf);
        }
    }
}

fn decompress_brotli(
    buffers: &mut BrotliBuffers,
    input: &[u8],
    output: &mut [u8],
) -> Result<(), PageError> {
    use brotli_decompressor::{BrotliDecompressStream, BrotliResult, BrotliState};

    let failed = PageError::Decompression {
        codec: CompressionCodec::Brotli,
    };
    // Dropping the state returns every buffer it holds.
    let mut state = BrotliState::new(
        BrotliAllocator(&mut buffers.bytes),
        BrotliAllocator(&mut buffers.words),
        BrotliAllocator(&mut buffers.codes),
    );
    let mut input_left = input.len();
    let mut input_offset = 0_usize;
    let mut output_left = output.len();
    let mut output_offset = 0_usize;
    let mut total = 0_usize;
    let result = BrotliDecompressStream(
        &mut input_left,
        &mut input_offset,
        input,
        &mut output_left,
        &mut output_offset,
        output,
        &mut total,
        &mut state,
    );
    match result {
        // Bytes after the end of the stream are refused, as they are for Zstd.
        BrotliResult::ResultSuccess if input_left != 0 => Err(failed),
        BrotliResult::ResultSuccess if output_offset == output.len() => Ok(()),
        BrotliResult::ResultSuccess => Err(PageError::DecompressedSize {
            expected: u32::try_from(output.len()).unwrap_or(u32::MAX),
            found: output_offset as u64,
        }),
        // A stream does not state its size, so one larger than `output` is only known
        // not to fit.
        BrotliResult::NeedsMoreOutput
        | BrotliResult::NeedsMoreInput
        | BrotliResult::ResultFailure => Err(failed),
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

    fn gzip_compress(plain: &[u8]) -> Vec<u8> {
        let mut compressor = libdeflater::Compressor::new(libdeflater::CompressionLvl::default());
        let mut member = vec![0_u8; compressor.gzip_compress_bound(plain.len())];
        let size = compressor.gzip_compress(plain, &mut member).unwrap();
        member.truncate(size);
        member
    }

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

    /// Brotli streams of 64 bytes of `5` and of nothing, as the `brotli` crate writes
    /// them at quality 5. Parkay has no Brotli compressor; the integration tests read
    /// pages of every shape that arrow-rs compressed.
    const BROTLI_RUN: [u8; 10] = [0x1B, 0x3F, 0x00, 0x00, 0x24, 0x0A, 0xE2, 0x99, 0x40, 0x12];
    const BROTLI_EMPTY: [u8; 1] = [0x3B];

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

    #[test]
    fn brotli_rejects_size_mismatch_and_corrupt_input() {
        let mut codecs = Codecs::new();
        let compressed = BROTLI_RUN.to_vec();
        let mut too_large = vec![0_u8; 65];
        assert_eq!(
            codecs.decompress(Codec::Brotli, &compressed, &mut too_large),
            Err(PageError::DecompressedSize {
                expected: 65,
                found: 64,
            })
        );
        let mut trailing = compressed.clone();
        trailing.extend_from_slice(&[0xDE, 0xAD]);
        // Empty, truncated, trailing bytes, and a stream larger than the page.
        for (bad, size) in [
            (&[][..], 64),
            (&compressed[..compressed.len() - 1], 64),
            (&trailing[..], 64),
            (&compressed[..], 63),
        ] {
            let mut out = vec![0_u8; size];
            assert_eq!(
                codecs.decompress(Codec::Brotli, bad, &mut out),
                Err(PageError::Decompression {
                    codec: CompressionCodec::Brotli,
                }),
                "{bad:02x?} into {size} bytes"
            );
        }
        // The decoder's buffers are reused after errors and across pages.
        for _ in 0..3 {
            let mut out = [0_u8; 64];
            codecs
                .decompress(Codec::Brotli, &compressed, &mut out)
                .unwrap();
            assert_eq!(out, [5_u8; 64]);
            codecs
                .decompress(Codec::Brotli, &BROTLI_EMPTY, &mut [])
                .unwrap();
        }
    }

    #[test]
    fn brotli_allocator_preserves_high_water_mark_without_truncating() {
        use brotli_decompressor::{Allocator, SliceWrapper, SliceWrapperMut};

        let mut pool: Vec<Vec<u8>> = Vec::new();
        {
            let mut alloc = BrotliAllocator(&mut pool);

            // Borrow a large buffer and fill it with a sentinel byte.
            let mut large = alloc.alloc_cell(4096);
            assert_eq!(large.slice().len(), 4096);
            large.slice_mut().fill(0xA5);
            alloc.free_cell(large);

            // Borrowing a smaller length must expose only the requested slice while
            // keeping the backing Vec at its high-water mark.
            let mut small = alloc.alloc_cell(64);
            assert_eq!(small.slice().len(), 64);
            assert_eq!(small.buf.len(), 4096);
            small.slice_mut().fill(0x5A);
            alloc.free_cell(small);

            // Borrowing the large length again must not have truncated or re-zeroed
            // the tail beyond the smaller borrow.
            let reused = alloc.alloc_cell(4096);
            assert_eq!(reused.slice().len(), 4096);
            assert_eq!(reused.buf.len(), 4096);
            assert!(reused.slice()[..64].iter().all(|&byte| byte == 0x5A));
            assert!(reused.slice()[64..].iter().all(|&byte| byte == 0xA5));
            alloc.free_cell(reused);

            // Growing past the high-water mark only zero-fills the newly added suffix.
            let grown = alloc.alloc_cell(8192);
            assert_eq!(grown.slice().len(), 8192);
            assert_eq!(grown.buf.len(), 8192);
            assert!(grown.slice()[..64].iter().all(|&byte| byte == 0x5A));
            assert!(grown.slice()[64..4096].iter().all(|&byte| byte == 0xA5));
            assert!(grown.slice()[4096..].iter().all(|&byte| byte == 0));
            alloc.free_cell(grown);
        }
        assert_eq!(pool.len(), 1);
        assert_eq!(pool[0].len(), 8192);

        // Encode an RFC 7932 Brotli stream using a single uncompressed meta-block
        // (WBITS=16, ISLAST=0, MNIBBLES=0, 16-bit MLEN-1, ISUNCOMPRESSED=1) followed
        // by an empty last meta-block (`0x03`).
        let brotli_uncompressed = |plain: &[u8]| -> Vec<u8> {
            if plain.is_empty() {
                return BROTLI_EMPTY.to_vec();
            }
            let mlen_minus_one = u16::try_from(plain.len() - 1).unwrap();
            let mut stream = Vec::with_capacity(plain.len() + 4);
            stream.push(u8::try_from((mlen_minus_one & 0x0F) << 4).unwrap());
            stream.push(u8::try_from((mlen_minus_one >> 4) & 0xFF).unwrap());
            stream.push(u8::try_from(((mlen_minus_one >> 12) & 0x0F) | 0x10).unwrap());
            stream.extend_from_slice(plain);
            stream.push(0x03);
            stream
        };

        // Verify real Brotli decompression across varying page sizes (large -> small ->
        // large -> empty -> medium -> compressed run) using one shared `Codecs`.
        let mut codecs = Codecs::new();
        for size in [65_536_usize, 128, 65_536, 0, 4096, 17, 65_536] {
            let plain: Vec<u8> = (0..size)
                .map(|index| u8::try_from((index.wrapping_mul(31) ^ (index >> 3)) & 0xFF).unwrap())
                .collect();
            let compressed = brotli_uncompressed(&plain);
            let mut out = vec![0xCC_u8; size];
            codecs
                .decompress(Codec::Brotli, &compressed, &mut out)
                .unwrap();
            assert_eq!(out, plain, "size {size}");
        }
        let mut run_out = [0_u8; 64];
        codecs
            .decompress(Codec::Brotli, &BROTLI_RUN, &mut run_out)
            .unwrap();
        assert_eq!(run_out, [5_u8; 64]);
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
    fn every_codec_round_trips_empty_compressible_and_incompressible_blocks() {
        let compressors: [(Codec, fn(&[u8]) -> Vec<u8>); 5] = [
            (Codec::Gzip, gzip_compress),
            (Codec::Snappy, |plain| {
                snap::raw::Encoder::new().compress_vec(plain).unwrap()
            }),
            (Codec::Lz4Raw, lz4_raw_compress),
            (Codec::Lz4, |plain| lz4_hadoop_frame(&[&[plain]])),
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
    fn zstd_reads_concatenated_frames() {
        let mut codecs = Codecs::new();
        // Concatenated frames are a valid Zstd stream.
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
}
