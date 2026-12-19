//! Fixed-block slack byte copies shared by spreading and variable-width decoders.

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
