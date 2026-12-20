//! Fixed-block slack byte copies and SIMD byte/substring search primitives.

use fearless_simd::{Level, dispatch, prelude::*, u8x16};

/// Fixed-block copy width for short strings and runs (covers up to 32 bytes with a single
/// branch-free 2x128-bit load/store pair instead of calling `memmove`).
pub(crate) const FIXED_COPY_LEN: usize = 32;

/// Cold fallback for [`copy_bytes_slack`] when `len > FIXED_COPY_LEN` or either slice
/// lacks 32 bytes of slack. Kept out-of-line so LLVM does not tail-merge the 32-byte
/// fixed-block copy into a `memcpy` call.
#[cold]
#[inline(never)]
fn copy_bytes_cold(dst: &mut [u8], src: &[u8]) {
    dst.copy_from_slice(src);
}

/// Copies `len` bytes from `src[data_start..]` to `dst[dst_pos..]`, using a branch-free
/// 32-byte fixed block when `len <= FIXED_COPY_LEN` and both slices have 32 bytes of
/// slack.
#[inline(always)]
pub(crate) fn copy_bytes_slack(
    src: &[u8],
    data_start: usize,
    dst: &mut [u8],
    dst_pos: usize,
    len: usize,
) {
    if len <= FIXED_COPY_LEN
        && let (Some(src_block), Some(dst_block)) = (
            src.get(data_start..)
                .and_then(<[u8]>::first_chunk::<FIXED_COPY_LEN>),
            dst.get_mut(dst_pos..)
                .and_then(<[u8]>::first_chunk_mut::<FIXED_COPY_LEN>),
        )
    {
        *dst_block = *src_block;
        return;
    }
    copy_bytes_cold(
        &mut dst[dst_pos..dst_pos + len],
        &src[data_start..data_start + len],
    );
}

/// Cold fallback for [`copy_prefix_within`] when `size > FIXED_COPY_LEN` or `dst` lacks
/// 32 bytes of slack at either offset. Kept out-of-line so LLVM does not bloat callers
/// or tail-merge the 32-byte fixed-block copy into a `memmove` call.
#[cold]
#[inline(never)]
fn copy_prefix_within_cold(
    dst: &mut [u8],
    source_start: usize,
    destination_start: usize,
    size: usize,
) {
    dst.copy_within(source_start..source_start + size, destination_start);
}

/// Copies the `size` bytes at `dst[source_start..]` to `dst[destination_start..]`
/// (`source_start + size <= destination_start`): a value's prefix, from the value before
/// it in the same output. A fixed 32-byte block when `size <= 32` and both have the room,
/// as [`copy_bytes_slack`] copies.
#[inline(always)]
pub(crate) fn copy_prefix_within(
    dst: &mut [u8],
    source_start: usize,
    destination_start: usize,
    size: usize,
) {
    debug_assert!(source_start + size <= destination_start);
    if size <= FIXED_COPY_LEN
        && let Some(block) = dst
            .get(source_start..)
            .and_then(<[u8]>::first_chunk::<FIXED_COPY_LEN>)
            .copied()
        && let Some(target) = dst
            .get_mut(destination_start..)
            .and_then(<[u8]>::first_chunk_mut::<FIXED_COPY_LEN>)
    {
        *target = block;
        return;
    }
    copy_prefix_within_cold(dst, source_start, destination_start, size);
}

/// Returns the index of the first occurrence of `byte` in `bytes`, scanning 16 bytes
/// (2x8-byte SWAR zero-byte test) per iteration for inputs of 8+ bytes.
#[inline]
pub(crate) fn find_byte(bytes: &[u8], byte: u8) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;

    if bytes.len() < 8 {
        return bytes.iter().position(|&b| b == byte);
    }

    let splat = u64::from(byte) * LO;
    let (words, tail) = bytes.as_chunks::<8>();
    let (pairs, rem_words) = words.as_chunks::<2>();
    let mut base = 0_usize;

    for &[c0, c1] in pairs {
        let x0 = u64::from_le_bytes(c0) ^ splat;
        let x1 = u64::from_le_bytes(c1) ^ splat;
        let m0 = x0.wrapping_sub(LO) & !x0 & HI;
        let m1 = x1.wrapping_sub(LO) & !x1 & HI;
        if (m0 | m1) != 0 {
            if m0 != 0 {
                return Some(base + (m0.trailing_zeros() >> 3) as usize);
            }
            return Some(base + 8 + (m1.trailing_zeros() >> 3) as usize);
        }
        base += 16;
    }

    for &chunk in rem_words {
        let x = u64::from_le_bytes(chunk) ^ splat;
        let m = x.wrapping_sub(LO) & !x & HI;
        if m != 0 {
            return Some(base + (m.trailing_zeros() >> 3) as usize);
        }
        base += 8;
    }

    for (offset, &b) in tail.iter().enumerate() {
        if b == byte {
            return Some(base + offset);
        }
    }
    None
}

/// Chooses a second probe offset `pos2` (`1..needle.len()`) for two-byte SIMD filtering,
/// preferring a byte distinct from `needle[0]` (e.g. avoiding repeated `"` delimiters in
/// JSON needles like `"\"collection\":\"app.bsky.feed.post\""`).
#[inline]
pub(crate) fn choose_second_probe_pos(needle: &[u8]) -> usize {
    debug_assert!(needle.len() >= 2);
    let first = needle[0];
    let last = needle.len() - 1;
    if needle[last] != first {
        return last;
    }
    let mid = needle.len() / 2;
    if needle[mid] != first {
        return mid;
    }
    for (idx, &b) in needle.iter().enumerate().skip(1) {
        if b != first {
            return idx;
        }
    }
    last
}

/// Scans `haystack` for the first occurrence of `needle` (`needle.len() >= 2`) using
/// pre-splatted 128-bit SIMD probe vectors `v1 = splat(needle[0])` and
/// `v2 = splat(needle[pos2])`.
///
/// Uses an overlapping final 16-byte SIMD chunk when `search_len >= 16` so haystacks of
/// `>= needle.len() + 15` bytes execute zero scalar tail iterations and skip non-matching
/// 16-byte blocks with a single `any()` horizontal check (`vmaxvq_u8` on NEON).
#[inline(always)]
pub(crate) fn find_subslice_simd<S: Simd>(
    simd: S,
    haystack: &[u8],
    needle: &[u8],
    pos2: usize,
    v1: u8x16<S>,
    v2: u8x16<S>,
) -> Option<usize> {
    if needle.len() > haystack.len() {
        return None;
    }
    let first = needle[0];
    let b2 = needle[pos2];
    let rest = &needle[1..];
    let limit = haystack.len() - needle.len();
    let search_len = limit + 1;

    if search_len >= 16 {
        let mut base = 0_usize;
        let last_base = search_len - 16;
        loop {
            let va = u8x16::from_slice(simd, &haystack[base..base + 16]);
            let vb = u8x16::from_slice(simd, &haystack[base + pos2..base + pos2 + 16]);
            let mut mask = (va.simd_eq(v1) & vb.simd_eq(v2)).to_bitmask() as u16;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                let start = base + bit;
                if &haystack[start + 1..start + needle.len()] == rest {
                    return Some(start);
                }
                mask &= mask - 1;
            }
            if base == last_base {
                return None;
            }
            base = (base + 16).min(last_base);
        }
    }

    for start in 0..=limit {
        if haystack[start] == first
            && haystack[start + pos2] == b2
            && &haystack[start + 1..start + needle.len()] == rest
        {
            return Some(start);
        }
    }
    None
}

/// Returns the starting byte index of the first occurrence of `needle` in `haystack`
/// (case-sensitive), using 16-byte SIMD two-byte pair filtering when `haystack` is large
/// enough.
#[inline]
pub(crate) fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let Some((&first, rest)) = needle.split_first() else {
        return Some(0);
    };
    if needle.len() > haystack.len() {
        return None;
    }
    if rest.is_empty() {
        return find_byte(haystack, first);
    }

    let pos2 = choose_second_probe_pos(needle);
    let b2 = needle[pos2];
    let limit = haystack.len() - needle.len();
    if limit + 1 >= 16 {
        return dispatch!(Level::new(), simd => {
            let v1 = u8x16::splat(simd, first);
            let v2 = u8x16::splat(simd, b2);
            find_subslice_simd(simd, haystack, needle, pos2, v1, v2)
        });
    }

    for start in 0..=limit {
        if haystack[start] == first
            && haystack[start + pos2] == b2
            && &haystack[start + 1..start + needle.len()] == rest
        {
            return Some(start);
        }
    }
    None
}
