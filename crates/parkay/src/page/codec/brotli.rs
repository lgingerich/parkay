//! Brotli page decompression with reusable scratch buffers.

use super::decompressed_size_error;
use crate::errors::PageError;
use crate::types::CompressionCodec;

/// Minimum per-buffer byte capacity retained in [`BrotliBuffers::bytes`] after at least
/// one valid page succeeds. Covers small valid pages without pinning multi-MiB ring
/// buffers from tiny pages with oversized window headers.
const BROTLI_MIN_RETAIN_BYTES: usize = 64 * 1024;

/// Slack added to the per-buffer retention cap so power-of-two Brotli ring buffers plus
/// `brotli-decompressor`'s write-ahead padding (~540 bytes) are retained without
/// thrashing on steady-state pages.
const BROTLI_RINGBUFFER_SLACK: usize = 4 * 1024;

/// Minimum byte cap retained for Huffman and word scratch tables after a valid page
/// succeeds.
const BROTLI_MIN_TABLE_RETAIN_BYTES: usize = 1024 * 1024;

/// The buffers the Brotli decoder asked for on earlier pages, kept so that it allocates
/// nothing once it has seen the largest valid page. Empty until a valid Brotli page is
/// read.
///
/// Retained `bytes` buffers are capped proportionally to the largest valid page
/// decompressed so far, and failed calls never raise that cap, so a corrupt tiny page
/// declaring a 16 MiB window cannot permanently pin 16 MiB in `Codecs`.
#[derive(Default)]
pub(super) struct BrotliBuffers {
    bytes: Vec<Vec<u8>>,
    words: Vec<Vec<u32>>,
    codes: Vec<Vec<brotli_decompressor::HuffmanCode>>,
    /// Maximum per-buffer capacity (in bytes) that `bytes` may retain, derived from the
    /// largest valid page decompressed so far (`0` until a valid page succeeds).
    bytes_retain_cap: usize,
}

impl BrotliBuffers {
    pub(super) fn is_initialized(&self) -> bool {
        !self.bytes.is_empty() || !self.words.is_empty() || !self.codes.is_empty()
    }

    /// Drops buffers whose capacity exceeds what valid pages seen so far justify.
    fn prune_oversized(&mut self) {
        if self.bytes_retain_cap == 0 {
            self.bytes.clear();
            self.words.clear();
            self.codes.clear();
        } else {
            let cap = self.bytes_retain_cap;
            let table_cap = cap.max(BROTLI_MIN_TABLE_RETAIN_BYTES);
            self.bytes.retain(|buf| buf.capacity() <= cap);
            self.words
                .retain(|buf| buf.capacity().saturating_mul(size_of::<u32>()) <= table_cap);
            self.codes.retain(|buf| {
                buf.capacity()
                    .saturating_mul(size_of::<brotli_decompressor::HuffmanCode>())
                    <= table_cap
            });
        }
    }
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

pub(super) fn decompress_brotli(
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
    let outcome = match result {
        // Bytes after the end of the stream are refused, as they are for Zstd.
        BrotliResult::ResultSuccess if input_left != 0 => Err(failed),
        BrotliResult::ResultSuccess if output_offset == output.len() => Ok(()),
        BrotliResult::ResultSuccess => {
            Err(decompressed_size_error(output.len(), output_offset as u64))
        }
        // A stream does not state its size, so one larger than `output` is only known
        // not to fit.
        BrotliResult::NeedsMoreOutput
        | BrotliResult::NeedsMoreInput
        | BrotliResult::ResultFailure => Err(failed),
    };
    // Return every lent buffer from `state` to `buffers` before pruning oversized
    // allocations.
    drop(state);
    if outcome.is_ok() {
        let page_cap = output
            .len()
            .max(BROTLI_MIN_RETAIN_BYTES)
            .saturating_mul(4)
            .saturating_add(BROTLI_RINGBUFFER_SLACK);
        buffers.bytes_retain_cap = buffers.bytes_retain_cap.max(page_cap);
    }
    buffers.prune_oversized();
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::codec::{Codec, Codecs};

    /// Brotli streams of 64 bytes of `5` and of nothing, as the `brotli` crate writes
    /// them at quality 5. Parkay has no Brotli compressor; the integration tests read
    /// pages of every shape that arrow-rs compressed.
    const BROTLI_RUN: [u8; 10] = [0x1B, 0x3F, 0x00, 0x00, 0x24, 0x0A, 0xE2, 0x99, 0x40, 0x12];
    const BROTLI_EMPTY: [u8; 1] = [0x3B];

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

    #[test]
    fn brotli_does_not_retain_oversized_ring_buffer_from_corrupt_wbits24_stream() {
        use brotli_decompressor::{BrotliDecompressStream, BrotliState};

        // Corrupt 8-byte Brotli stream declaring WBITS=24 (16 MiB window), ISLAST=0,
        // MNIBBLES=2 (24-bit MLEN-1 = 0xFF_FFFF -> 16 MiB), ISUNCOMPRESSED=1, followed
        // by 4 truncated payload bytes.
        let corrupt_wbits24: [u8; 8] = [0xCF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00];

        // First verify that `brotli-decompressor` actually allocates a multi-MiB ring
        // buffer for this tiny corrupt input when unpruned.
        let mut unpruned = BrotliBuffers::default();
        {
            let mut state = BrotliState::new(
                BrotliAllocator(&mut unpruned.bytes),
                BrotliAllocator(&mut unpruned.words),
                BrotliAllocator(&mut unpruned.codes),
            );
            let mut in_left = corrupt_wbits24.len();
            let mut in_off = 0_usize;
            let mut out = [0_u8; 64];
            let mut out_left = out.len();
            let mut out_off = 0_usize;
            let mut total = 0_usize;
            let _ = BrotliDecompressStream(
                &mut in_left,
                &mut in_off,
                &corrupt_wbits24,
                &mut out_left,
                &mut out_off,
                &mut out,
                &mut total,
                &mut state,
            );
        }
        let unpruned_max = unpruned.bytes.iter().map(Vec::capacity).max().unwrap_or(0);
        assert!(
            unpruned_max >= 1024 * 1024,
            "test vector must trigger multi-MiB ring buffer allocation, got {unpruned_max}"
        );

        // On fresh `BrotliBuffers`, a corrupt tiny WBITS=24 stream fails and retains
        // zero buffers.
        let mut fresh = BrotliBuffers::default();
        let mut out = [0_u8; 64];
        assert_eq!(
            decompress_brotli(&mut fresh, &corrupt_wbits24, &mut out),
            Err(PageError::Decompression {
                codec: CompressionCodec::Brotli,
            })
        );
        assert!(!fresh.is_initialized());
        assert_eq!(fresh.bytes.iter().map(Vec::capacity).sum::<usize>(), 0);

        // After a valid small page succeeds, steady-state buffers are retained, and a
        // subsequent corrupt WBITS=24 stream still cannot pin a multi-MiB buffer.
        decompress_brotli(&mut fresh, &BROTLI_RUN, &mut out).unwrap();
        assert_eq!(out, [5_u8; 64]);
        assert!(fresh.is_initialized());

        assert_eq!(
            decompress_brotli(&mut fresh, &corrupt_wbits24, &mut out),
            Err(PageError::Decompression {
                codec: CompressionCodec::Brotli,
            })
        );
        let retained_bytes_total: usize = fresh.bytes.iter().map(Vec::capacity).sum();
        assert!(
            retained_bytes_total < 1024 * 1024,
            "corrupt WBITS=24 stream pinned {retained_bytes_total} bytes in BrotliBuffers"
        );
        assert!(
            fresh
                .bytes
                .iter()
                .all(|buf| buf.capacity() <= fresh.bytes_retain_cap)
        );

        // Valid pages continue to decompress cleanly afterward.
        out.fill(0);
        decompress_brotli(&mut fresh, &BROTLI_RUN, &mut out).unwrap();
        assert_eq!(out, [5_u8; 64]);
    }
}
