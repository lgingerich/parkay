//! Zero-allocation compaction kernels for selection-aware column reads.
//!
//! Each kernel compacts rows selected by an LSB-first bitmask (`1` = keep, `0` = drop)
//! from a dense staging block into the caller's Arrow-layout output buffers.

use crate::primitives::{BITS_AT_WINDOW, Bits, BitsMut, bits_at, compact_bits, copy_bytes_slack};

/// Reads the `index`-th little-endian unsigned offset (`4` or `8` bytes) from `offsets`.
#[inline]
fn read_offset<const OFF_BYTES: usize>(offsets: &[u8], index: usize) -> usize {
    let base = index * OFF_BYTES;
    if OFF_BYTES == 4 {
        let bytes = [
            offsets[base],
            offsets[base + 1],
            offsets[base + 2],
            offsets[base + 3],
        ];
        u32::from_le_bytes(bytes) as usize
    } else {
        debug_assert_eq!(OFF_BYTES, 8);
        let bytes = [
            offsets[base],
            offsets[base + 1],
            offsets[base + 2],
            offsets[base + 3],
            offsets[base + 4],
            offsets[base + 5],
            offsets[base + 6],
            offsets[base + 7],
        ];
        u64::from_le_bytes(bytes) as usize
    }
}

/// Writes `offset` as a `4`- or `8`-byte little-endian integer into slot `index` of `offsets`.
#[inline]
fn write_offset<const OFF_BYTES: usize>(offsets: &mut [u8], index: usize, offset: u64) {
    let base = index * OFF_BYTES;
    if OFF_BYTES == 4 {
        offsets[base..base + 4].copy_from_slice(&(offset as u32).to_le_bytes());
    } else {
        debug_assert_eq!(OFF_BYTES, 8);
        offsets[base..base + 8].copy_from_slice(&offset.to_le_bytes());
    }
}

/// Compacts up to `window` fixed-width rows of `width` bytes from the front of `src`
/// selected by `word` (with `window_mask` having its low `window` bits set) into the front
/// of `dst`, returning the number of rows written.
#[inline(always)]
fn compact_fixed_word(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    mut word: u64,
    window_mask: u64,
    window: usize,
) -> usize {
    if word == 0 {
        return 0;
    }
    if word == window_mask {
        let bytes = window * width;
        dst[..bytes].copy_from_slice(&src[..bytes]);
        return window;
    }
    let mut written = 0_usize;
    while word != 0 {
        let bit = word.trailing_zeros() as usize;
        word &= word - 1;
        let src_base = bit * width;
        let dst_base = written * width;
        dst[dst_base..dst_base + width].copy_from_slice(&src[src_base..src_base + width]);
        written += 1;
    }
    written
}

/// Compacts `row_count` fixed-width rows of `width` bytes from `src` selected by
/// `mask[mask_start .. mask_start + row_count]` into `dst` using unaligned `BITS_AT_WINDOW`
/// bit windows, returning the number of selected rows written.
#[inline(always)]
fn compact_fixed_unaligned(
    src: &[u8],
    width: usize,
    mask: &[u8],
    mask_start: usize,
    row_count: usize,
    dst: &mut [u8],
) -> usize {
    let mut written = 0_usize;
    let mut pos = 0_usize;
    // Bounded: every pass advances `pos` by `1..=BITS_AT_WINDOW`.
    while pos < row_count {
        let window = (row_count - pos).min(BITS_AT_WINDOW);
        let window_mask = (1_u64 << window) - 1;
        let word = bits_at(mask, mask_start + pos) & window_mask;
        written += compact_fixed_word(
            &src[pos * width..],
            &mut dst[written * width..],
            width,
            word,
            window_mask,
            window,
        );
        pos += window;
    }
    written
}

const fn build_compact_shuffle<const WIDTH: usize, const BASE_BYTE: u8>() -> [[u8; 16]; 16] {
    let mut table = [[0x80_u8; 16]; 16];
    let mut mask = 0_usize;
    // Bounded: 16 four-bit selection masks.
    while mask < 16 {
        let mut out_lane = 0_usize;
        let mut bit = 0_usize;
        // Bounded: 4 lanes per nibble.
        while bit < 4 {
            if (mask >> bit) & 1 != 0 {
                let dst_base = out_lane * WIDTH;
                let src_base = BASE_BYTE + (bit * WIDTH) as u8;
                let mut byte = 0_usize;
                // Bounded: WIDTH bytes per element (1, 2, or 4).
                while byte < WIDTH {
                    table[mask][dst_base + byte] = src_base + byte as u8;
                    byte += 1;
                }
                out_lane += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    table
}

const COMPACT1_SHUFFLE: [[u8; 16]; 16] = build_compact_shuffle::<1, 0>();
const COMPACT2_LOW_SHUFFLE: [[u8; 16]; 16] = build_compact_shuffle::<2, 0>();
const COMPACT2_HIGH_SHUFFLE: [[u8; 16]; 16] = build_compact_shuffle::<2, 8>();
const COMPACT4_SHUFFLE: [[u8; 16]; 16] = build_compact_shuffle::<4, 0>();

const _: () = assert!(size_of::<[[u8; 16]; 16]>() == 256);

const fn build_compact8_shuffle() -> [[u8; 16]; 4] {
    let mut table = [[0x80_u8; 16]; 4];
    let mut mask = 0_usize;
    // Bounded: 4 two-bit selection masks.
    while mask < 4 {
        let mut out_lane = 0_usize;
        let mut bit = 0_usize;
        // Bounded: 2 lanes per 128-bit vector of 8-byte elements.
        while bit < 2 {
            if (mask >> bit) & 1 != 0 {
                let dst_base = out_lane * 8;
                let src_base = (bit * 8) as u8;
                let mut byte = 0_usize;
                // Bounded: 8 bytes per element.
                while byte < 8 {
                    table[mask][dst_base + byte] = src_base + byte as u8;
                    byte += 1;
                }
                out_lane += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    table
}

const COMPACT8_SHUFFLE: [[u8; 16]; 4] = build_compact8_shuffle();

const _: () = assert!(size_of::<[[u8; 16]; 4]>() == 64);

/// Returns whether the runtime SIMD level provides a fast hardware byte-shuffle
/// (`vqtbl1q_u8` on NEON, `pshufb` on SSE4.2/AVX2/AVX-512, `i8x16.swizzle` on WASM SIMD128).
#[inline]
fn has_hardware_swizzle(level: fearless_simd::Level) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        !level.is_fallback() && level.as_sse2().is_none()
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        !level.is_fallback()
    }
}

#[inline(always)]
fn compact_fixed_1_simd<S: fearless_simd::Simd>(
    simd: S,
    src: &[u8],
    mask_bytes: &[u8],
    dst: &mut [u8],
) -> (usize, usize) {
    use fearless_simd::{SimdBase as _, u8x16};

    let (src_chunks, _) = src.as_chunks::<16>();
    let (mask_pairs, _) = mask_bytes.as_chunks::<2>();
    debug_assert!(mask_pairs.len() <= src_chunks.len());

    let mut processed_bytes = 0_usize;
    let mut dst_pos = 0_usize;
    let step4 = u8x16::splat(simd, 4);
    let step8 = u8x16::splat(simd, 8);
    let step12 = u8x16::splat(simd, 12);

    // Bounded: each iteration consumes 2 mask bytes (16 rows = 16 source bytes) while at least
    // 28 destination bytes remain so all four 16-byte SIMD stores stay strictly in bounds.
    for (&[byte0, byte1], src_16) in mask_pairs.iter().zip(src_chunks) {
        if dst.len() - dst_pos < 28 {
            break;
        }
        processed_bytes += 2;
        if (byte0 | byte1) == 0 {
            continue;
        }
        if (byte0 & byte1) == 0xFF {
            dst[dst_pos..dst_pos + 16].copy_from_slice(src_16);
            dst_pos += 16;
            continue;
        }
        let data = u8x16::from_slice(simd, src_16);

        let n0 = usize::from(byte0 & 0x0F);
        if n0 != 0 {
            let idx = u8x16::from_slice(simd, &COMPACT1_SHUFFLE[n0]);
            data.swizzle_dyn(idx)
                .store_slice(&mut dst[dst_pos..dst_pos + 16]);
            dst_pos += n0.count_ones() as usize;
        }
        let n1 = usize::from(byte0 >> 4);
        if n1 != 0 {
            let idx = u8x16::from_slice(simd, &COMPACT1_SHUFFLE[n1]) + step4;
            data.swizzle_dyn(idx)
                .store_slice(&mut dst[dst_pos..dst_pos + 16]);
            dst_pos += n1.count_ones() as usize;
        }
        let n2 = usize::from(byte1 & 0x0F);
        if n2 != 0 {
            let idx = u8x16::from_slice(simd, &COMPACT1_SHUFFLE[n2]) + step8;
            data.swizzle_dyn(idx)
                .store_slice(&mut dst[dst_pos..dst_pos + 16]);
            dst_pos += n2.count_ones() as usize;
        }
        let n3 = usize::from(byte1 >> 4);
        if n3 != 0 {
            let idx = u8x16::from_slice(simd, &COMPACT1_SHUFFLE[n3]) + step12;
            data.swizzle_dyn(idx)
                .store_slice(&mut dst[dst_pos..dst_pos + 16]);
            dst_pos += n3.count_ones() as usize;
        }
    }

    (processed_bytes, dst_pos)
}

#[inline(always)]
fn compact_fixed_2_simd<S: fearless_simd::Simd>(
    simd: S,
    src: &[u8],
    mask_bytes: &[u8],
    dst: &mut [u8],
) -> (usize, usize) {
    use fearless_simd::{SimdBase as _, u8x16};

    let (src_chunks, _) = src.as_chunks::<16>();
    debug_assert!(mask_bytes.len() <= src_chunks.len());

    let mut processed = 0_usize;
    let mut dst_pos = 0_usize;

    // Bounded: each iteration consumes one mask byte (8 rows = 16 source bytes) while at least
    // 24 destination bytes remain so both 16-byte SIMD stores stay strictly in bounds.
    for (&byte, src_16) in mask_bytes.iter().zip(src_chunks) {
        if dst.len() - dst_pos < 24 {
            break;
        }
        processed += 1;
        if byte == 0 {
            continue;
        }
        if byte == 0xFF {
            dst[dst_pos..dst_pos + 16].copy_from_slice(src_16);
            dst_pos += 16;
            continue;
        }
        let data = u8x16::from_slice(simd, src_16);
        let low_nibble = usize::from(byte & 0x0F);
        if low_nibble != 0 {
            let idx = u8x16::from_slice(simd, &COMPACT2_LOW_SHUFFLE[low_nibble]);
            data.swizzle_dyn(idx)
                .store_slice(&mut dst[dst_pos..dst_pos + 16]);
            dst_pos += (low_nibble.count_ones() as usize) * 2;
        }
        let high_nibble = usize::from(byte >> 4);
        if high_nibble != 0 {
            let idx = u8x16::from_slice(simd, &COMPACT2_HIGH_SHUFFLE[high_nibble]);
            data.swizzle_dyn(idx)
                .store_slice(&mut dst[dst_pos..dst_pos + 16]);
            dst_pos += (high_nibble.count_ones() as usize) * 2;
        }
    }

    (processed, dst_pos)
}

#[inline(always)]
fn compact_fixed_4_simd<S: fearless_simd::Simd>(
    simd: S,
    src: &[u8],
    mask_bytes: &[u8],
    dst: &mut [u8],
) -> (usize, usize) {
    use fearless_simd::{SimdBase as _, u8x16};

    let (src_chunks, _) = src.as_chunks::<32>();
    debug_assert!(mask_bytes.len() <= src_chunks.len());

    let mut processed = 0_usize;
    let mut dst_pos = 0_usize;

    // Bounded: each iteration consumes one mask byte (8 rows = 32 source bytes) while at least
    // 32 destination bytes remain so both 16-byte SIMD stores stay strictly in bounds.
    for (&byte, src_32) in mask_bytes.iter().zip(src_chunks) {
        if dst.len() - dst_pos < 32 {
            break;
        }
        processed += 1;
        if byte == 0 {
            continue;
        }
        if byte == 0xFF {
            dst[dst_pos..dst_pos + 32].copy_from_slice(src_32);
            dst_pos += 32;
            continue;
        }
        let low_nibble = usize::from(byte & 0x0F);
        if low_nibble != 0 {
            let data = u8x16::from_slice(simd, &src_32[..16]);
            let idx = u8x16::from_slice(simd, &COMPACT4_SHUFFLE[low_nibble]);
            data.swizzle_dyn(idx)
                .store_slice(&mut dst[dst_pos..dst_pos + 16]);
            dst_pos += (low_nibble.count_ones() as usize) * 4;
        }
        let high_nibble = usize::from(byte >> 4);
        if high_nibble != 0 {
            let data = u8x16::from_slice(simd, &src_32[16..32]);
            let idx = u8x16::from_slice(simd, &COMPACT4_SHUFFLE[high_nibble]);
            data.swizzle_dyn(idx)
                .store_slice(&mut dst[dst_pos..dst_pos + 16]);
            dst_pos += (high_nibble.count_ones() as usize) * 4;
        }
    }

    (processed, dst_pos)
}

#[inline(always)]
fn compact_fixed_8_simd<S: fearless_simd::Simd>(
    simd: S,
    src: &[u8],
    mask_bytes: &[u8],
    dst: &mut [u8],
) -> (usize, usize) {
    use fearless_simd::{SimdBase as _, u8x16};

    let (src_chunks, _) = src.as_chunks::<64>();
    debug_assert!(mask_bytes.len() <= src_chunks.len());

    let mut processed = 0_usize;
    let mut dst_pos = 0_usize;

    // Bounded: each iteration consumes one mask byte (8 rows = 64 source bytes) while at least
    // 64 destination bytes remain so all four 16-byte SIMD stores stay strictly in bounds.
    for (&byte, src_64) in mask_bytes.iter().zip(src_chunks) {
        if dst.len() - dst_pos < 64 {
            break;
        }
        processed += 1;
        if byte == 0 {
            continue;
        }
        if byte == 0xFF {
            dst[dst_pos..dst_pos + 64].copy_from_slice(src_64);
            dst_pos += 64;
            continue;
        }
        let mut shift = 0_u32;
        let mut src_off = 0_usize;
        // Bounded: 4 two-row pairs per mask byte.
        while src_off < 64 {
            let pair = usize::from((byte >> shift) & 0x03);
            let data = u8x16::from_slice(simd, &src_64[src_off..src_off + 16]);
            let idx = u8x16::from_slice(simd, &COMPACT8_SHUFFLE[pair]);
            data.swizzle_dyn(idx)
                .store_slice(&mut dst[dst_pos..dst_pos + 16]);
            dst_pos += ((pair & 1) + (pair >> 1)) * 8;
            shift += 2;
            src_off += 16;
        }
    }

    (processed, dst_pos)
}

/// Compacts `WIDTH`-byte fixed-width rows from `src` selected by
/// `mask[mask_offset .. mask_offset + row_count]` into `dst`, returning the number of
/// selected rows written.
///
/// # Panics
///
/// Panics if `src.len() < row_count * WIDTH`, `mask` does not hold
/// `mask_offset + row_count` bits, or `dst` cannot hold all selected rows.
fn compact_fixed<const WIDTH: usize>(
    src: &[u8],
    mask: &[u8],
    mask_offset: u32,
    row_count: u32,
    dst: &mut [u8],
) -> u32 {
    if row_count == 0 {
        return 0;
    }
    let count = row_count as usize;
    let mask_start = mask_offset as usize;
    assert!(count * WIDTH <= src.len());
    assert!((u64::from(mask_offset) + u64::from(row_count)).div_ceil(8) <= mask.len() as u64);

    let mut written = 0_usize;
    let mut pos = 0_usize;

    // Fast path when `mask_start` is byte-aligned: portable SIMD byte-shuffle for 1/2/4/8-byte
    // rows when hardware shuffle is available, then stream 64-bit mask words for remaining words.
    if mask_start.is_multiple_of(8) {
        let min_rows = if WIDTH == 1 { 16 } else { 8 };
        if matches!(WIDTH, 1 | 2 | 4 | 8) && count >= min_rows {
            let level = fearless_simd::Level::new();
            if has_hardware_swizzle(level) {
                let full_bytes = count >> 3;
                let mask_byte = mask_start >> 3;
                let mask_slice = &mask[mask_byte..mask_byte + full_bytes];
                let (bytes_processed, dst_bytes) = match WIDTH {
                    1 => fearless_simd::dispatch!(
                        level,
                        simd => compact_fixed_1_simd(simd, src, mask_slice, dst)
                    ),
                    2 => fearless_simd::dispatch!(
                        level,
                        simd => compact_fixed_2_simd(simd, src, mask_slice, dst)
                    ),
                    4 => fearless_simd::dispatch!(
                        level,
                        simd => compact_fixed_4_simd(simd, src, mask_slice, dst)
                    ),
                    8 => fearless_simd::dispatch!(
                        level,
                        simd => compact_fixed_8_simd(simd, src, mask_slice, dst)
                    ),
                    _ => unreachable!(),
                };
                pos = bytes_processed * 8;
                written = dst_bytes / WIDTH;
            }
        }

        let remaining = count - pos;
        let full_words = remaining >> 6;
        let mask_byte = (mask_start + pos) >> 3;
        let (chunks, _) = mask[mask_byte..mask_byte + full_words * 8].as_chunks::<8>();
        for chunk in chunks {
            let word = u64::from_le_bytes(*chunk);
            written += compact_fixed_word(
                &src[pos * WIDTH..],
                &mut dst[written * WIDTH..],
                WIDTH,
                word,
                u64::MAX,
                64,
            );
            pos += 64;
        }
    }

    // General path (any bit offset, plus `< 64`-row tail of the aligned path).
    if pos < count {
        written += compact_fixed_unaligned(
            &src[pos * WIDTH..],
            WIDTH,
            mask,
            mask_start + pos,
            count - pos,
            &mut dst[written * WIDTH..],
        );
    }

    u32::try_from(written).unwrap_or(u32::MAX)
}

/// Compacts `width`-byte fixed-width rows from `src` selected by
/// `mask[mask_offset .. mask_offset + row_count]` into `dst`, for arbitrary runtime
/// `FIXED_LEN_BYTE_ARRAY` widths. Returns the number of selected rows written.
///
/// # Panics
///
/// Panics if `width == 0`, `src.len() < row_count * width`, `mask` does not hold
/// `mask_offset + row_count` bits, or `dst` cannot hold all selected rows.
fn compact_fixed_runtime(
    src: &[u8],
    width: usize,
    mask: &[u8],
    mask_offset: u32,
    row_count: u32,
    dst: &mut [u8],
) -> u32 {
    if row_count == 0 {
        return 0;
    }
    assert!(width > 0);
    let count = row_count as usize;
    let mask_start = mask_offset as usize;
    assert!(count.checked_mul(width).is_some_and(|n| n <= src.len()));
    assert!((u64::from(mask_offset) + u64::from(row_count)).div_ceil(8) <= mask.len() as u64);

    let written = compact_fixed_unaligned(src, width, mask, mask_start, count, dst);
    u32::try_from(written).unwrap_or(u32::MAX)
}

/// Dispatches fixed-width compaction to a specialized const-generic kernel for common
/// widths (`1, 2, 4, 8, 16, 32`) and falls back to [`compact_fixed_runtime`] for other
/// `FIXED_LEN_BYTE_ARRAY` widths.
#[inline]
pub(in crate::column) fn compact_fixed_bytes(
    src: &[u8],
    width: u32,
    mask: &[u8],
    mask_offset: u32,
    row_count: u32,
    dst: &mut [u8],
) -> u32 {
    match width {
        1 => compact_fixed::<1>(src, mask, mask_offset, row_count, dst),
        2 => compact_fixed::<2>(src, mask, mask_offset, row_count, dst),
        4 => compact_fixed::<4>(src, mask, mask_offset, row_count, dst),
        8 => compact_fixed::<8>(src, mask, mask_offset, row_count, dst),
        16 => compact_fixed::<16>(src, mask, mask_offset, row_count, dst),
        32 => compact_fixed::<32>(src, mask, mask_offset, row_count, dst),
        other => compact_fixed_runtime(src, other as usize, mask, mask_offset, row_count, dst),
    }
}

/// Compacts leaf or ancestor validity bits from `src[src_offset .. src_offset + row_count]`
/// selected by `mask[mask_offset .. mask_offset + row_count]` into `dst` at `dst_offset`.
///
/// Returns `(rows_written, null_count)` where `null_count` is the exact number of `0`
/// bits among the compacted rows.
#[inline]
pub(in crate::column) fn compact_validity(
    src: &[u8],
    src_offset: u32,
    mask: &[u8],
    mask_offset: u32,
    row_count: u32,
    dst: &mut [u8],
    dst_offset: u32,
) -> (u32, u32) {
    let (written, valid) = compact_bits(
        Bits {
            bytes: src,
            bit_offset: src_offset as usize,
        },
        Bits {
            bytes: mask,
            bit_offset: mask_offset as usize,
        },
        BitsMut {
            bytes: dst,
            bit_offset: dst_offset as usize,
        },
        row_count,
    );
    (written, written - valid)
}

/// Compacts variable-width (`BYTE_ARRAY`) rows from staged `(src_values, src_offsets)`
/// selected by `mask[mask_offset .. mask_offset + row_count]` into
/// `(dst_values, dst_offsets)`.
///
/// `src_offsets` holds `(row_count + 1)` 32-bit little-endian offsets starting at `0`.
/// `dst_offsets` holds the ending offsets for the selected rows (4 bytes per selected
/// row; the caller's leading offset `dst_base_offset` sits immediately before
/// `dst_offsets`).
///
/// Returns `Some((rows_written, bytes_written))`, or `None` if `dst_values` or
/// `dst_offsets` does not have room or 32-bit offsets would exceed `i32::MAX`.
#[expect(
    clippy::too_many_arguments,
    reason = "slice-based compaction kernel mirroring source and destination Arrow buffers"
)]
pub(in crate::column) fn compact_byte_array<const OFF_BYTES: usize>(
    src_values: &[u8],
    src_offsets: &[u8],
    mask: &[u8],
    mask_offset: u32,
    row_count: u32,
    dst_values: &mut [u8],
    dst_offsets: &mut [u8],
    dst_base_offset: u64,
) -> Option<(u32, usize)> {
    if row_count == 0 {
        return Some((0, 0));
    }
    let count = row_count as usize;
    let mask_start = mask_offset as usize;
    assert!((count + 1) * OFF_BYTES <= src_offsets.len());
    assert!((u64::from(mask_offset) + u64::from(row_count)).div_ceil(8) <= mask.len() as u64);

    let offset_max = if OFF_BYTES == 4 {
        u64::from(i32::MAX.cast_unsigned())
    } else {
        i64::MAX.cast_unsigned()
    };
    let mut written = 0_usize;
    let mut dst_pos = 0_usize;
    let mut pos = 0_usize;

    // Bounded: every pass advances `pos` by `1..=BITS_AT_WINDOW`.
    while pos < count {
        let window = (count - pos).min(BITS_AT_WINDOW);
        let window_mask = (1_u64 << window) - 1;
        let mut word = bits_at(mask, mask_start + pos) & window_mask;
        if word == 0 {
            pos += window;
            continue;
        }
        if word == window_mask {
            let start = read_offset::<OFF_BYTES>(src_offsets, pos);
            let end = read_offset::<OFF_BYTES>(src_offsets, pos + window);
            let run_bytes = end.checked_sub(start)?;
            if dst_pos.checked_add(run_bytes)? > dst_values.len()
                || (written + window) * OFF_BYTES > dst_offsets.len()
            {
                return None;
            }
            let new_end_offset = dst_base_offset.checked_add((dst_pos + run_bytes) as u64)?;
            if new_end_offset > offset_max {
                return None;
            }
            dst_values[dst_pos..dst_pos + run_bytes].copy_from_slice(&src_values[start..end]);
            let base = dst_base_offset + dst_pos as u64;
            for i in 0..window {
                let row_end = read_offset::<OFF_BYTES>(src_offsets, pos + i + 1);
                let shifted = base + (row_end - start) as u64;
                write_offset::<OFF_BYTES>(dst_offsets, written + i, shifted);
            }
            dst_pos += run_bytes;
            written += window;
            pos += window;
            continue;
        }
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            word &= word - 1;
            let row = pos + bit;
            let start = read_offset::<OFF_BYTES>(src_offsets, row);
            let end = read_offset::<OFF_BYTES>(src_offsets, row + 1);
            let len = end.checked_sub(start)?;
            if dst_pos.checked_add(len)? > dst_values.len()
                || (written + 1) * OFF_BYTES > dst_offsets.len()
            {
                return None;
            }
            let new_end_offset = dst_base_offset.checked_add((dst_pos + len) as u64)?;
            if new_end_offset > offset_max {
                return None;
            }
            if len > 0 {
                copy_bytes_slack(src_values, start, dst_values, dst_pos, len);
            }
            dst_pos += len;
            write_offset::<OFF_BYTES>(dst_offsets, written, new_end_offset);
            written += 1;
        }
        pos += window;
    }

    Some((u32::try_from(written).unwrap_or(u32::MAX), dst_pos))
}

/// Compacts 16-byte German-style views (`BinaryView` / `Utf8View`) from staged
/// `(src_values, src_views)` selected by `mask[mask_offset .. mask_offset + row_count]`
/// into `(dst_values, dst_views)`.
///
/// Inline views (`len <= 12`) are copied verbatim without touching `dst_values`; out-of-line
/// views (`len > 12`) have their bytes copied into `dst_values` and their `(buffer_index,
/// offset)` updated.
#[expect(
    clippy::too_many_arguments,
    reason = "slice-based compaction kernel mirroring source and destination Arrow view buffers"
)]
pub(in crate::column) fn compact_byte_views(
    src_values: &[u8],
    src_views: &[u8],
    mask: &[u8],
    mask_offset: u32,
    row_count: u32,
    dst_values: &mut [u8],
    dst_views: &mut [u8],
    dst_base_offset: u32,
    dst_buffer_index: u32,
) -> Option<(u32, usize)> {
    if row_count == 0 {
        return Some((0, 0));
    }
    let count = row_count as usize;
    let mask_start = mask_offset as usize;
    assert!(count * 16 <= src_views.len());
    assert!((u64::from(mask_offset) + u64::from(row_count)).div_ceil(8) <= mask.len() as u64);

    let offset_max = u64::from(i32::MAX.cast_unsigned());
    let buf_idx_bytes = dst_buffer_index.to_le_bytes();
    let mut written = 0_usize;
    let mut dst_pos = 0_usize;
    let mut pos = 0_usize;

    // Bounded: every pass advances `pos` by `1..=BITS_AT_WINDOW`.
    while pos < count {
        let window = (count - pos).min(BITS_AT_WINDOW);
        let window_mask = (1_u64 << window) - 1;
        let mut word = bits_at(mask, mask_start + pos) & window_mask;
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            word &= word - 1;
            let row = pos + bit;
            if (written + 1) * 16 > dst_views.len() {
                return None;
            }
            let src_base = row * 16;
            let mut view = [0_u8; 16];
            view.copy_from_slice(&src_views[src_base..src_base + 16]);
            let len = u32::from_le_bytes([view[0], view[1], view[2], view[3]]) as usize;
            if len > 12 {
                let src_off = u32::from_le_bytes([view[12], view[13], view[14], view[15]]) as usize;
                if dst_pos.checked_add(len)? > dst_values.len() {
                    return None;
                }
                let new_off = u64::from(dst_base_offset) + dst_pos as u64;
                if new_off + len as u64 > offset_max {
                    return None;
                }
                copy_bytes_slack(src_values, src_off, dst_values, dst_pos, len);
                view[8..12].copy_from_slice(&buf_idx_bytes);
                view[12..16].copy_from_slice(&(new_off as u32).to_le_bytes());
                dst_pos += len;
            }
            let dst_base = written * 16;
            dst_views[dst_base..dst_base + 16].copy_from_slice(&view);
            written += 1;
        }
        pos += window;
    }

    Some((u32::try_from(written).unwrap_or(u32::MAX), dst_pos))
}

/// Dispatches [`compact_byte_array`] to 32-bit or 64-bit offsets based on `large_offsets`.
#[expect(
    clippy::too_many_arguments,
    reason = "slice-based compaction dispatcher mirroring source and destination Arrow buffers"
)]
#[inline]
pub(in crate::column) fn compact_byte_array_bytes(
    src_values: &[u8],
    src_offsets: &[u8],
    mask: &[u8],
    mask_offset: u32,
    row_count: u32,
    dst_values: &mut [u8],
    dst_offsets: &mut [u8],
    dst_base_offset: u64,
    large_offsets: bool,
) -> Option<(u32, usize)> {
    if large_offsets {
        compact_byte_array::<8>(
            src_values,
            src_offsets,
            mask,
            mask_offset,
            row_count,
            dst_values,
            dst_offsets,
            dst_base_offset,
        )
    } else {
        compact_byte_array::<4>(
            src_values,
            src_offsets,
            mask,
            mask_offset,
            row_count,
            dst_values,
            dst_offsets,
            dst_base_offset,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bit_at(bytes: &[u8], index: usize) -> bool {
        (bytes[index >> 3] >> (index & 7)) & 1 != 0
    }

    #[test]
    fn compact_fixed_all_widths_and_alignments() {
        let mask: Vec<u8> = (0_u8..40)
            .map(|i| i.wrapping_mul(73).wrapping_add(19))
            .collect();
        for width in [1_u32, 2, 3, 4, 5, 8, 12, 16, 20, 32] {
            let w = width as usize;
            for mask_offset in [0_u32, 1, 5, 7, 8, 13] {
                for row_count in [0_u32, 1, 7, 8, 63, 64, 65, 130, 256] {
                    let src: Vec<u8> = (0..row_count as usize * w)
                        .map(|i| ((i * 31 + 7) & 0xFF) as u8)
                        .collect();
                    let mut expected = Vec::new();
                    let mut expected_rows = 0_u32;
                    for r in 0..row_count as usize {
                        if bit_at(&mask, mask_offset as usize + r) {
                            expected.extend_from_slice(&src[r * w..(r + 1) * w]);
                            expected_rows += 1;
                        }
                    }
                    let mut dst = vec![0xAA_u8; expected.len()];
                    let written =
                        compact_fixed_bytes(&src, width, &mask, mask_offset, row_count, &mut dst);
                    assert_eq!(
                        written, expected_rows,
                        "w={width} off={mask_offset} n={row_count}"
                    );
                    assert_eq!(dst, expected, "w={width} off={mask_offset} n={row_count}");
                }
            }
        }
    }

    #[test]
    fn compact_fixed_simd_tight_buffers_all_byte_patterns() {
        fn check_width<const WIDTH: usize>() {
            let check_tight = |mask: &[u8], mask_offset: u32, row_count: u32| {
                let src: Vec<u8> = (0..row_count as usize * WIDTH)
                    .map(|i| ((i * 29 + 13) & 0xFF) as u8)
                    .collect();
                let mut expected = Vec::new();
                let mut expected_rows = 0_u32;
                for r in 0..row_count as usize {
                    if bit_at(mask, mask_offset as usize + r) {
                        expected.extend_from_slice(&src[r * WIDTH..(r + 1) * WIDTH]);
                        expected_rows += 1;
                    }
                }
                let mut dst = vec![0xAA_u8; expected.len()];
                let written = compact_fixed::<WIDTH>(&src, mask, mask_offset, row_count, &mut dst);
                assert_eq!(
                    written,
                    expected_rows,
                    "w={WIDTH} off={mask_offset} n={row_count} mask_len={}",
                    mask.len()
                );
                assert_eq!(
                    dst,
                    expected,
                    "w={WIDTH} off={mask_offset} n={row_count} mask_len={}",
                    mask.len()
                );
            };

            // Every 8-bit mask pattern across tight buffers: < 1 byte, exact, and multi-word.
            for pattern in 0_u8..=255 {
                for repeats in [1_usize, 2, 9, 17] {
                    let mask = vec![pattern; repeats];
                    check_tight(&mask, 0, (repeats * 8) as u32);
                }
                // Dense prefix followed by every single-byte tail pattern to stress NEON -> scalar handoff.
                let mask = [0xFF, 0xFF, 0xFF, 0xFF, pattern];
                check_tight(&mask, 0, 40);
            }

            // Multi-word mask containing all 256 byte patterns with aligned offsets and non-byte tails.
            let all_patterns: Vec<u8> = (0_u8..=255).collect();
            for mask_offset in [0_u32, 8, 64] {
                for row_count in [8_u32, 13, 64, 65, 255, 2048 - mask_offset] {
                    check_tight(&all_patterns, mask_offset, row_count);
                }
            }
        }

        check_width::<1>();
        check_width::<2>();
        check_width::<4>();
        check_width::<8>();
    }

    #[test]
    fn compact_validity_counts_nulls_and_preserves_prefix() {
        let src = [0b1011_0100_u8, 0b0110_1011, 0b1111_0000];
        let mask = [0b0101_1101_u8, 0b1100_1010, 0b0011_1100];
        for src_off in [0_u32, 3] {
            for mask_off in [0_u32, 5] {
                for dst_off in [0_u32, 1, 7, 11] {
                    let row_count = 16_u32;
                    let mut dst = vec![0x5A_u8; 8];
                    let before = dst.clone();
                    let (written, nulls) = compact_validity(
                        &src, src_off, &mask, mask_off, row_count, &mut dst, dst_off,
                    );
                    let mut exp_bits = Vec::new();
                    for r in 0..row_count as usize {
                        if bit_at(&mask, mask_off as usize + r) {
                            exp_bits.push(bit_at(&src, src_off as usize + r));
                        }
                    }
                    assert_eq!(written as usize, exp_bits.len());
                    assert_eq!(nulls as usize, exp_bits.iter().filter(|&&v| !v).count());
                    for i in 0..dst_off as usize {
                        assert_eq!(bit_at(&dst, i), bit_at(&before, i));
                    }
                    for (i, &exp) in exp_bits.iter().enumerate() {
                        assert_eq!(bit_at(&dst, dst_off as usize + i), exp);
                    }
                    if written > 0 {
                        let end = dst_off as usize + written as usize;
                        for i in end..end.div_ceil(8) * 8 {
                            assert!(!bit_at(&dst, i), "trailing bit {i} must be 0");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn compact_byte_array_handles_runs_empty_strings_and_room_checks() {
        let strings: [&[u8]; 70] = std::array::from_fn(|i| match i % 5 {
            0 => b"".as_slice(),
            1 => b"a".as_slice(),
            2 => b"hello".as_slice(),
            3 => b"parkay-selection".as_slice(),
            _ => b"xy".as_slice(),
        });
        let mut src_values = Vec::new();
        let mut src_offsets = Vec::new();
        src_offsets.extend_from_slice(&0_u32.to_le_bytes());
        for s in strings {
            src_values.extend_from_slice(s);
            src_offsets.extend_from_slice(&u32::try_from(src_values.len()).unwrap().to_le_bytes());
        }

        // Mix of all-1s (first 60 bits) and alternating bits.
        let mut mask = vec![0xFF_u8; 10];
        mask[7] = 0b1010_1111;
        mask[8] = 0b0101_0101;

        for mask_offset in [0_u32, 3, 7] {
            let mut exp_values = Vec::new();
            let mut exp_offsets = Vec::new();
            let base_offset = 100_u32;
            for (i, s) in strings.iter().enumerate() {
                if bit_at(&mask, mask_offset as usize + i) {
                    exp_values.extend_from_slice(s);
                    let off = base_offset + u32::try_from(exp_values.len()).unwrap();
                    exp_offsets.extend_from_slice(&off.to_le_bytes());
                }
            }
            let exp_rows = u32::try_from(exp_offsets.len() / 4).unwrap();
            let mut dst_values = vec![0_u8; exp_values.len()];
            let mut dst_offsets = vec![0_u8; exp_offsets.len()];
            let (rows, bytes) = compact_byte_array::<4>(
                &src_values,
                &src_offsets,
                &mask,
                mask_offset,
                70,
                &mut dst_values,
                &mut dst_offsets,
                u64::from(base_offset),
            )
            .unwrap();
            assert_eq!(rows, exp_rows);
            assert_eq!(bytes, exp_values.len());
            assert_eq!(dst_values, exp_values);
            assert_eq!(dst_offsets, exp_offsets);

            // Insufficient dst_values room returns None.
            if !exp_values.is_empty() {
                let mut short_values = vec![0_u8; exp_values.len() - 1];
                let mut dst_offsets2 = vec![0_u8; exp_offsets.len()];
                assert_eq!(
                    compact_byte_array::<4>(
                        &src_values,
                        &src_offsets,
                        &mask,
                        mask_offset,
                        70,
                        &mut short_values,
                        &mut dst_offsets2,
                        u64::from(base_offset),
                    ),
                    None
                );
            }
        }
    }
}
