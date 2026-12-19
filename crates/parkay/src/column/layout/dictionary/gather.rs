//! Fixed-width, narrow-code, and `BYTE_ARRAY` dictionary gather/fill/spread kernels.

use super::INDEX_BLOCK_LEN;
use super::buffer::SHORT_DICT_SLOT_SIZE;
use crate::column::layout::blocks::{DENSE_BLOCK_SIZE, ensure_dense_staging};
use crate::column::layout::byte_array::{ByteArrayOutput, byte_array_output_value_count};
use crate::errors::RleError;
use crate::primitives::{
    BitMaskSlice, copy_bytes_slack, for_each_set_run, spread_mapped, spread_values,
    unpack_groups_u8,
};

/// What decoded dictionary indices are written out as: the fixed-width values they index
/// (of any width), or the indices themselves as narrow unsigned codes (`1 | 2 | 4` bytes).
pub(super) trait DenseEmit {
    /// Bytes each row takes in the output. A constant for every emitter but
    /// [`FixedGatherWidth`].
    fn width(&self) -> usize;
    fn emit_repeated(&self, value: u32, dst: &mut [u8]);
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]);
    /// Attempts to emit `group_count * 8` tightly bit-packed values (`bit_width` bits
    /// each) directly from `packed` into `dst`, validating `< dict_len` when `!bounded`.
    /// Returns `Ok(true)` if handled directly without staging through `[u32; 512]`.
    fn try_emit_packed(
        &self,
        _packed: &[u8],
        _bit_width: u8,
        _bounded: bool,
        _dict_len: u32,
        _dst: &mut [u8],
    ) -> Result<bool, RleError> {
        Ok(false)
    }
    /// Spreads `indices` (length = valid count in `row_count`, at most
    /// [`INDEX_BLOCK_LEN`]) into `dst` according to `validity`, staging in
    /// `dense_staging` where that avoids gathering dictionary values for null rows.
    fn spread_indices(
        &self,
        indices: &[u32],
        validity: &[u8],
        bit_offset: usize,
        dst: &mut [u8],
        row_count: usize,
        dense_staging: &mut Vec<u8>,
    );
}

/// Emits the `W`-byte values of a power-of-two fixed-width dictionary.
pub(super) struct FixedGather<'a, const W: usize>(pub(super) &'a [u8]);

impl<const W: usize> DenseEmit for FixedGather<'_, W> {
    fn width(&self) -> usize {
        W
    }
    fn emit_repeated(&self, value: u32, dst: &mut [u8]) {
        fill_fixed::<W>(self.0, value, dst);
    }
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]) {
        gather_fixed::<W>(self.0, indices, dst);
    }
    fn try_emit_packed(
        &self,
        packed: &[u8],
        bit_width: u8,
        bounded: bool,
        dict_len: u32,
        dst: &mut [u8],
    ) -> Result<bool, RleError> {
        match bit_width {
            8 => {
                if !bounded {
                    validate_packed_u8(packed, dict_len)?;
                }
                gather_fixed_u8::<W>(self.0, packed, dst);
                Ok(true)
            }
            16 => {
                if !bounded {
                    validate_packed_u16(packed, dict_len)?;
                }
                gather_fixed_u16::<W>(self.0, packed, dst);
                Ok(true)
            }
            _ => Ok(false),
        }
    }
    fn spread_indices(
        &self,
        indices: &[u32],
        validity: &[u8],
        bit_offset: usize,
        dst: &mut [u8],
        row_count: usize,
        dense_staging: &mut Vec<u8>,
    ) {
        const { assert!(INDEX_BLOCK_LEN * W <= DENSE_BLOCK_SIZE) };
        let dense = &mut ensure_dense_staging(dense_staging, DENSE_BLOCK_SIZE)[..indices.len() * W];
        gather_fixed::<W>(self.0, indices, dense);
        debug_assert_eq!(dst.len(), row_count * W);
        let window = BitMaskSlice {
            bytes: validity,
            bit_offset,
            // A step's rows are a `u32`, and its indices no more.
            ones_count: u32::try_from(indices.len()).unwrap_or(u32::MAX),
        };
        spread_values::<W>(dense, window, dst);
    }
}

/// Emits the values of a power-of-two fixed-width dictionary whose width is known only at
/// run time.
pub(super) struct FixedGatherWidth<'a> {
    dictionary: &'a [u8],
    width: usize,
    mask: usize,
}

impl<'a> FixedGatherWidth<'a> {
    /// Builds a run-time-width gather emitter, validating the power-of-two dictionary
    /// entry count once so per-run / per-block gather kernels avoid `%` and `/`.
    ///
    /// An empty dictionary (permitted when every row in the page is null) gets `mask = 0`;
    /// the RLE decoder rejects any index lookup against `dict_len = 0` before emitting.
    pub(super) fn new(dictionary: &'a [u8], width: usize) -> Self {
        assert_ne!(width, 0);
        let mask = if dictionary.is_empty() {
            0
        } else {
            power_of_two_entry_count(dictionary, width) - 1
        };
        Self {
            dictionary,
            width,
            mask,
        }
    }
}

impl DenseEmit for FixedGatherWidth<'_> {
    fn width(&self) -> usize {
        self.width
    }
    fn emit_repeated(&self, value: u32, dst: &mut [u8]) {
        fill_fixed_width(self.dictionary, self.width, self.mask, value, dst);
    }
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]) {
        gather_fixed_width(self.dictionary, self.width, self.mask, indices, dst);
    }
    fn spread_indices(
        &self,
        indices: &[u32],
        validity: &[u8],
        bit_offset: usize,
        dst: &mut [u8],
        row_count: usize,
        _dense_staging: &mut Vec<u8>,
    ) {
        spread_gather_fixed_width(self, indices, validity, bit_offset, dst, row_count);
    }
}

/// Emits the indices themselves as `W`-byte unsigned codes.
pub(super) struct Codes<const W: usize>;

impl<const W: usize> DenseEmit for Codes<W> {
    fn width(&self) -> usize {
        W
    }
    fn emit_repeated(&self, value: u32, dst: &mut [u8]) {
        fill_codes::<W>(value, dst);
    }
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]) {
        write_codes::<W>(indices, dst);
    }
    fn try_emit_packed(
        &self,
        packed: &[u8],
        bit_width: u8,
        bounded: bool,
        dict_len: u32,
        dst: &mut [u8],
    ) -> Result<bool, RleError> {
        match (W, bit_width) {
            (1, 8) => {
                if !bounded {
                    validate_packed_u8(packed, dict_len)?;
                }
                dst.copy_from_slice(packed);
                Ok(true)
            }
            (1, 1..=7) => {
                unpack_groups_u8(packed, dst, bit_width);
                if !bounded {
                    validate_packed_u8(dst, dict_len)?;
                }
                Ok(true)
            }
            (2 | 4, 8) => {
                if !bounded {
                    validate_packed_u8(packed, dict_len)?;
                }
                widen_packed_u8::<W>(packed, dst);
                Ok(true)
            }
            (2 | 4, 1..=7 | 9..=15) => {
                unpack_codes_le::<W>(packed, dst, bit_width);
                if !bounded {
                    if W == 2 {
                        validate_packed_u16(dst, dict_len)?;
                    } else {
                        validate_packed_u32_le(dst, dict_len)?;
                    }
                }
                Ok(true)
            }
            (2, 16) => {
                if !bounded {
                    validate_packed_u16(packed, dict_len)?;
                }
                dst.copy_from_slice(packed);
                Ok(true)
            }
            (4, 16) => {
                if !bounded {
                    validate_packed_u16(packed, dict_len)?;
                }
                let (src_pairs, src_rem) = packed.as_chunks::<2>();
                let (dst_quads, dst_rem) = dst.as_chunks_mut::<4>();
                assert_eq!(src_rem.len(), 0);
                assert_eq!(dst_rem.len(), 0);
                assert_eq!(src_pairs.len(), dst_quads.len());
                for (&pair, out) in src_pairs.iter().zip(dst_quads.iter_mut()) {
                    *out = [pair[0], pair[1], 0, 0];
                }
                Ok(true)
            }
            (4, 32) => {
                if !bounded {
                    validate_packed_u32_le(packed, dict_len)?;
                }
                dst.copy_from_slice(packed);
                Ok(true)
            }
            _ => Ok(false),
        }
    }
    fn spread_indices(
        &self,
        indices: &[u32],
        validity: &[u8],
        bit_offset: usize,
        dst: &mut [u8],
        row_count: usize,
        _dense_staging: &mut Vec<u8>,
    ) {
        spread_codes::<W>(indices, validity, bit_offset, dst, row_count);
    }
}

/// Gathers `indices.len()` fixed-width `W`-byte values from a power-of-two `dict` buffer
/// into `dst`.
///
/// Callers must have already validated every index `< dict_len <= dict.len() / W`.
///
/// # Panics
///
/// Panics if `dict` does not hold a power-of-two number of `W`-byte entries or if
/// `dst.len() != indices.len() * W`.
fn gather_fixed<const W: usize>(dict: &[u8], indices: &[u32], dst: &mut [u8]) {
    let (dict_vals, dict_rem) = dict.as_chunks::<W>();
    assert_eq!(dict_rem.len(), 0);
    assert!(dict_vals.len().is_power_of_two());
    assert_eq!(dst.len(), indices.len() * W);

    let mask = dict_vals.len() - 1;
    let (dst_vals, _) = dst.as_chunks_mut::<W>();
    let (idx_chunks, idx_tail) = indices.as_chunks::<8>();
    let (dst_chunks, dst_tail) = dst_vals.as_chunks_mut::<8>();

    for (idxs, out) in idx_chunks.iter().zip(dst_chunks.iter_mut()) {
        *out = std::array::from_fn(|lane| dict_vals[(idxs[lane] as usize) & mask]);
    }
    for (&idx, out) in idx_tail.iter().zip(dst_tail.iter_mut()) {
        *out = dict_vals[(idx as usize) & mask];
    }
}

/// Validates that every `u8` index in `values` is strictly less than `max_exclusive`.
fn validate_packed_u8(values: &[u8], max_exclusive: u32) -> Result<(), RleError> {
    if max_exclusive == 0 {
        if let Some(&first) = values.first() {
            return Err(RleError::ValueOutOfRange {
                value: u32::from(first),
                max: 0,
            });
        }
        return Ok(());
    }
    let max_val = u32::from(values.iter().copied().fold(0_u8, u8::max));
    if max_val >= max_exclusive {
        return Err(RleError::ValueOutOfRange {
            value: max_val,
            max: max_exclusive - 1,
        });
    }
    Ok(())
}

/// Validates that every little-endian `u16` index in `values` is `< max_exclusive`.
fn validate_packed_u16(values: &[u8], max_exclusive: u32) -> Result<(), RleError> {
    let (pairs, _) = values.as_chunks::<2>();
    if max_exclusive == 0 {
        if let Some(&first) = pairs.first() {
            return Err(RleError::ValueOutOfRange {
                value: u32::from(u16::from_le_bytes(first)),
                max: 0,
            });
        }
        return Ok(());
    }
    let max_val = u32::from(
        pairs
            .iter()
            .map(|&b| u16::from_le_bytes(b))
            .fold(0_u16, u16::max),
    );
    if max_val >= max_exclusive {
        return Err(RleError::ValueOutOfRange {
            value: max_val,
            max: max_exclusive - 1,
        });
    }
    Ok(())
}

/// Validates that every little-endian `u32` index in `values` is `< max_exclusive`.
fn validate_packed_u32_le(values: &[u8], max_exclusive: u32) -> Result<(), RleError> {
    let (quads, _) = values.as_chunks::<4>();
    if max_exclusive == 0 {
        if let Some(&first) = quads.first() {
            return Err(RleError::ValueOutOfRange {
                value: u32::from_le_bytes(first),
                max: 0,
            });
        }
        return Ok(());
    }
    let max_val = quads
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .fold(0_u32, u32::max);
    if max_val >= max_exclusive {
        return Err(RleError::ValueOutOfRange {
            value: max_val,
            max: max_exclusive - 1,
        });
    }
    Ok(())
}

/// Gathers `indices.len()` fixed-width `W`-byte values from a power-of-two `dict` buffer
/// directly from packed 8-bit `u8` indices, bypassing `[u32; 512]` staging.
fn gather_fixed_u8<const W: usize>(dict: &[u8], indices: &[u8], dst: &mut [u8]) {
    let (dict_vals, dict_rem) = dict.as_chunks::<W>();
    assert_eq!(dict_rem.len(), 0);
    assert!(dict_vals.len().is_power_of_two());
    assert_eq!(dst.len(), indices.len() * W);

    let mask = dict_vals.len() - 1;
    let (dst_vals, _) = dst.as_chunks_mut::<W>();
    let (idx_chunks, idx_tail) = indices.as_chunks::<8>();
    let (dst_chunks, dst_tail) = dst_vals.as_chunks_mut::<8>();

    for (idxs, out) in idx_chunks.iter().zip(dst_chunks.iter_mut()) {
        *out = std::array::from_fn(|lane| dict_vals[usize::from(idxs[lane]) & mask]);
    }
    for (&idx, out) in idx_tail.iter().zip(dst_tail.iter_mut()) {
        *out = dict_vals[usize::from(idx) & mask];
    }
}

/// Gathers `indices.len() / 2` fixed-width `W`-byte values from a power-of-two `dict`
/// buffer directly from packed little-endian 16-bit indices, bypassing `[u32; 512]`
/// staging.
fn gather_fixed_u16<const W: usize>(dict: &[u8], indices: &[u8], dst: &mut [u8]) {
    let (dict_vals, dict_rem) = dict.as_chunks::<W>();
    assert_eq!(dict_rem.len(), 0);
    assert!(dict_vals.len().is_power_of_two());
    let (pairs, rem) = indices.as_chunks::<2>();
    assert_eq!(rem.len(), 0);
    assert_eq!(dst.len(), pairs.len() * W);

    let mask = dict_vals.len() - 1;
    let (dst_vals, _) = dst.as_chunks_mut::<W>();
    let (idx_chunks, idx_tail) = pairs.as_chunks::<8>();
    let (dst_chunks, dst_tail) = dst_vals.as_chunks_mut::<8>();

    for (idxs, out) in idx_chunks.iter().zip(dst_chunks.iter_mut()) {
        *out = std::array::from_fn(|lane| {
            dict_vals[usize::from(u16::from_le_bytes(idxs[lane])) & mask]
        });
    }
    for (&idx, out) in idx_tail.iter().zip(dst_tail.iter_mut()) {
        *out = dict_vals[usize::from(u16::from_le_bytes(idx)) & mask];
    }
}

/// Fills `dst` with copies of the single `W`-byte dictionary entry at `index`.
///
/// # Panics
///
/// Panics if `dict` does not hold a power-of-two number of `W`-byte entries or if
/// `dst.len()` is not a multiple of `W`.
fn fill_fixed<const W: usize>(dict: &[u8], index: u32, dst: &mut [u8]) {
    let (dict_vals, dict_rem) = dict.as_chunks::<W>();
    assert_eq!(dict_rem.len(), 0);
    assert!(dict_vals.len().is_power_of_two());
    let (dst_vals, dst_rem) = dst.as_chunks_mut::<W>();
    assert_eq!(dst_rem.len(), 0);

    let value = dict_vals[(index as usize) & (dict_vals.len() - 1)];
    dst_vals.fill(value);
}

/// The number of `width`-byte entries in `dict`, checked to be a power of two.
pub(super) fn power_of_two_entry_count(dict: &[u8], width: usize) -> usize {
    assert_ne!(width, 0);
    assert!(dict.len().is_multiple_of(width));
    let entry_count = dict.len() / width;
    assert!(entry_count.is_power_of_two());
    entry_count
}

/// Copies the `width`-byte entries of `dict` at `indices`, masked by `mask`, into `dst`.
///
/// An entry of at most 32 bytes is copied as a fixed 32-byte block where both sides have
/// room, as short strings are: the bytes past the entry land on rows written next, and a
/// copy of a length known only at run time would otherwise be a `memcpy` call per row.
#[inline]
fn gather_entries(dict: &[u8], width: usize, mask: usize, indices: &[u32], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), indices.len() * width);
    for (row, &index) in indices.iter().enumerate() {
        let start = (index as usize & mask) * width;
        copy_bytes_slack(dict, start, dst, row * width, width);
    }
}

/// Gathers the `width`-byte entries of a power-of-two `dict` (pre-validated `mask =
/// entry_count - 1`) at validated `indices` into `dst`: the counterpart of
/// [`gather_fixed`] for a width known only at run time.
///
/// # Panics
///
/// Panics if `dst.len() != indices.len() * width`.
pub(super) fn gather_fixed_width(
    dict: &[u8],
    width: usize,
    mask: usize,
    indices: &[u32],
    dst: &mut [u8],
) {
    debug_assert_ne!(width, 0);
    debug_assert!(dict.is_empty() || (mask + 1).is_power_of_two());
    debug_assert!(dict.is_empty() || dict.len() == (mask + 1) * width);
    assert_eq!(dst.len(), indices.len() * width);
    gather_entries(dict, width, mask, indices, dst);
}

/// Fills `dst` with repeated copies of `pattern`.
///
/// Power-of-two short patterns (`1`, `2`, `4`, `8` bytes) use typed chunk fills so LLVM
/// emits inline stores/`memset` rather than calling `memmove` on every doubling step.
#[inline]
fn fill_repeated_bytes(dst: &mut [u8], pattern: &[u8]) {
    let len = pattern.len();
    debug_assert_ne!(len, 0);
    debug_assert!(dst.len().is_multiple_of(len));
    if dst.is_empty() {
        return;
    }
    match len {
        1 => dst.fill(pattern[0]),
        2 => {
            let (chunks, _) = dst.as_chunks_mut::<2>();
            chunks.fill([pattern[0], pattern[1]]);
        }
        4 => {
            let (chunks, _) = dst.as_chunks_mut::<4>();
            chunks.fill([pattern[0], pattern[1], pattern[2], pattern[3]]);
        }
        8 => {
            let (chunks, _) = dst.as_chunks_mut::<8>();
            chunks.fill([
                pattern[0], pattern[1], pattern[2], pattern[3], pattern[4], pattern[5], pattern[6],
                pattern[7],
            ]);
        }
        _ => {
            dst[..len].copy_from_slice(pattern);
            let mut filled = len;
            // Bounded: `filled` at least doubles every pass, up to `dst.len()`.
            while filled < dst.len() {
                let count = filled.min(dst.len() - filled);
                dst.copy_within(..count, filled);
                filled += count;
            }
        }
    }
}

/// Fills `dst` with copies of the `width`-byte entry of a power-of-two `dict`
/// (pre-validated `mask = entry_count - 1`) at `index`: the counterpart of [`fill_fixed`]
/// for a width known only at run time.
pub(super) fn fill_fixed_width(dict: &[u8], width: usize, mask: usize, index: u32, dst: &mut [u8]) {
    debug_assert_ne!(width, 0);
    debug_assert!(dict.is_empty() || (mask + 1).is_power_of_two());
    debug_assert!(dict.is_empty() || dict.len() == (mask + 1) * width);
    debug_assert!(dst.len().is_multiple_of(width));
    if dst.is_empty() {
        return;
    }
    let start = (index as usize & mask) * width;
    fill_repeated_bytes(dst, &dict[start..start + width]);
}

/// Gathers the `width`-byte entries of `gather`'s power-of-two dictionary at validated
/// `indices` into the rows of `dst` whose bit in `validity` (from `bit_offset`) is `1`,
/// one gather per run of valid rows. `dst` holds `row_count` rows, and `indices` one
/// index per valid row. Null rows' bytes are unspecified.
///
/// Unlike [`spread_values`] after [`gather_fixed`], this needs no staging buffer for the
/// dense values, whose size a run-time width does not bound.
///
/// # Panics
///
/// Panics if `dst.len() != row_count * gather.width` or if `validity` is shorter than the
/// rows.
pub(super) fn spread_gather_fixed_width(
    gather: &FixedGatherWidth<'_>,
    indices: &[u32],
    validity: &[u8],
    bit_offset: usize,
    dst: &mut [u8],
    row_count: usize,
) {
    let width = gather.width;
    debug_assert_ne!(width, 0);
    debug_assert!(gather.dictionary.is_empty() || (gather.mask + 1).is_power_of_two());
    debug_assert!(
        gather.dictionary.is_empty() || gather.dictionary.len() == (gather.mask + 1) * width
    );
    assert_eq!(dst.len(), row_count * width);
    assert!((bit_offset + row_count).div_ceil(8) <= validity.len());
    let valid_count = for_each_set_run(validity, bit_offset, row_count, |dense, row, count| {
        gather_entries(
            gather.dictionary,
            width,
            gather.mask,
            &indices[dense..dense + count],
            &mut dst[row * width..(row + count) * width],
        );
    });
    debug_assert_eq!(valid_count, indices.len());
}

/// The low `W` bytes (`1`, `2`, or `4`) of a validated dictionary index: its `W`-byte
/// little-endian unsigned code.
#[inline]
fn code_bytes<const W: usize>(index: u32) -> [u8; W] {
    const { assert!(W <= 4) };
    let bytes = index.to_le_bytes();
    let mut out = [0_u8; W];
    out.copy_from_slice(&bytes[..W]);
    out
}

/// Widens byte-packed `u8` codes directly into `OUT_W`-byte little-endian codes in `dst`.
fn widen_packed_u8<const OUT_W: usize>(packed: &[u8], dst: &mut [u8]) {
    let (dst_lanes, rem) = dst.as_chunks_mut::<OUT_W>();
    assert_eq!(rem.len(), 0);
    assert_eq!(packed.len(), dst_lanes.len());
    for (&byte, out) in packed.iter().zip(dst_lanes.iter_mut()) {
        *out = code_bytes::<OUT_W>(u32::from(byte));
    }
}

/// Unpacks 8-value bit-packed groups of `BW` bits (`1..=7` or `9..=15`) directly into
/// `OUT_W`-byte little-endian codes in `dst`, bypassing `[u32; 512]` staging.
fn unpack_codes_bw<const BW: usize, const OUT_W: usize>(src: &[u8], dst: &mut [u8]) {
    const { assert!(BW >= 1 && BW <= 15 && BW != 8) };
    const { assert!(OUT_W <= 4) };
    let (src_chunks, src_rem) = src.as_chunks::<BW>();
    let (dst_lanes, dst_rem) = dst.as_chunks_mut::<OUT_W>();
    let (dst_groups, group_rem) = dst_lanes.as_chunks_mut::<8>();
    assert_eq!(src_rem.len(), 0);
    assert_eq!(dst_rem.len(), 0);
    assert_eq!(group_rem.len(), 0);
    assert_eq!(src_chunks.len(), dst_groups.len());
    if BW <= 7 {
        let mask = (1_u64 << BW) - 1;
        for (in_group, out_group) in src_chunks.iter().zip(dst_groups.iter_mut()) {
            let mut bytes = [0_u8; 8];
            bytes[..BW].copy_from_slice(in_group);
            let word = u64::from_le_bytes(bytes);
            for (i, slot) in out_group.iter_mut().enumerate() {
                *slot = code_bytes::<OUT_W>(((word >> (i * BW)) & mask) as u32);
            }
        }
    } else {
        let mask = (1_u128 << BW) - 1;
        for (in_group, out_group) in src_chunks.iter().zip(dst_groups.iter_mut()) {
            let mut bytes = [0_u8; 16];
            bytes[..BW].copy_from_slice(in_group);
            let word = u128::from_le_bytes(bytes);
            for (i, slot) in out_group.iter_mut().enumerate() {
                *slot = code_bytes::<OUT_W>(((word >> (i * BW)) & mask) as u32);
            }
        }
    }
}

/// Dispatches non-byte-aligned packed bit widths (`1..=7` and `9..=15`) directly into
/// `OUT_W`-byte little-endian codes in `dst`.
fn unpack_codes_le<const OUT_W: usize>(src: &[u8], dst: &mut [u8], bit_width: u8) {
    match bit_width {
        1 => unpack_codes_bw::<1, OUT_W>(src, dst),
        2 => unpack_codes_bw::<2, OUT_W>(src, dst),
        3 => unpack_codes_bw::<3, OUT_W>(src, dst),
        4 => unpack_codes_bw::<4, OUT_W>(src, dst),
        5 => unpack_codes_bw::<5, OUT_W>(src, dst),
        6 => unpack_codes_bw::<6, OUT_W>(src, dst),
        7 => unpack_codes_bw::<7, OUT_W>(src, dst),
        9 => unpack_codes_bw::<9, OUT_W>(src, dst),
        10 => unpack_codes_bw::<10, OUT_W>(src, dst),
        11 => unpack_codes_bw::<11, OUT_W>(src, dst),
        12 => unpack_codes_bw::<12, OUT_W>(src, dst),
        13 => unpack_codes_bw::<13, OUT_W>(src, dst),
        14 => unpack_codes_bw::<14, OUT_W>(src, dst),
        15 => unpack_codes_bw::<15, OUT_W>(src, dst),
        other => panic!("unexpected bit_width {other} for unpack_codes_le"),
    }
}

/// Writes validated `indices` (`< 256^W`) as `W`-byte little-endian unsigned codes into
/// `dst`.
///
/// # Panics
///
/// Panics if `dst.len() != indices.len() * W`.
pub(super) fn write_codes<const W: usize>(indices: &[u32], dst: &mut [u8]) {
    assert_eq!(dst.len(), indices.len() * W);
    let (dst_chunks, _) = dst.as_chunks_mut::<W>();
    for (&index, out) in indices.iter().zip(dst_chunks.iter_mut()) {
        *out = code_bytes(index);
    }
}

/// Fused `W`-byte code write + spread into `row_count` rows of `dst` according to
/// `validity`.
///
/// # Panics
///
/// Panics if slice lengths do not match `row_count`, `indices.len()`, and `bit_offset`.
pub(super) fn spread_codes<const W: usize>(
    indices: &[u32],
    validity: &[u8],
    bit_offset: usize,
    dst: &mut [u8],
    row_count: usize,
) {
    spread_mapped::<W, u32, _>(
        indices,
        validity,
        bit_offset,
        dst,
        row_count,
        code_bytes::<W>,
    );
}

/// Fills `dst` with `W`-byte little-endian unsigned codes equal to `value`.
///
/// # Panics
///
/// Panics if `dst.len()` is not a multiple of `W`.
pub(super) fn fill_codes<const W: usize>(value: u32, dst: &mut [u8]) {
    let (dst_chunks, rem) = dst.as_chunks_mut::<W>();
    assert_eq!(rem.len(), 0);
    dst_chunks.fill(code_bytes(value));
}

/// Outcome of gathering `BYTE_ARRAY` values from a dictionary into a [`ByteArrayOutput`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ByteArrayGatherResult {
    /// Number of values successfully written into `output.values` and `output.offsets`.
    pub(super) count: u32,
    /// Number of value bytes written into `output.values`.
    pub(super) dst_written: u32,
    /// If `output.values` lacked room for the next string, its byte length; otherwise `None`.
    pub(super) next_value_size: Option<u32>,
}

/// Gathers `BYTE_ARRAY` strings for validated `indices` from a power-of-two `dict_entries`
/// table (`[start, len]` pairs) and 32-byte-padded `dict_values` into `output`.
///
/// Stops before the first value whose bytes do not fit in `output.values`, reporting its
/// length in [`ByteArrayGatherResult::next_value_size`].
///
/// Callers must validate `output` via `byte_array_output_value_count`, pass a non-empty
/// power-of-two `dict_entries`, and size `output.offsets` to `indices.len() * 4`.
#[must_use]
#[inline(never)]
pub(super) fn gather_byte_arrays(
    dict_values: &[u8],
    dict_entries: &[[u32; 2]],
    indices: &[u32],
    output: ByteArrayOutput<'_>,
) -> ByteArrayGatherResult {
    debug_assert!(dict_entries.len().is_power_of_two());
    debug_assert_eq!(byte_array_output_value_count(&output), indices.len());
    let Some(mask) = dict_entries.len().checked_sub(1) else {
        return ByteArrayGatherResult {
            count: 0,
            dst_written: 0,
            next_value_size: None,
        };
    };

    let ByteArrayOutput {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
    } = output;
    let row_count = indices.len();
    let (offset_chunks, _) = dst_offsets.as_chunks_mut::<4>();
    let mut dst_pos = 0_usize;
    let mut cur_offset = base_offset;

    for (i, (&idx, off_slot)) in indices.iter().zip(offset_chunks.iter_mut()).enumerate() {
        let [start_u32, len_u32] = dict_entries[(idx as usize) & mask];
        let len = len_u32 as usize;
        if len > dst_values.len() - dst_pos {
            return ByteArrayGatherResult {
                count: i as u32,
                dst_written: dst_pos as u32,
                next_value_size: Some(len_u32),
            };
        }
        copy_bytes_slack(dict_values, start_u32 as usize, dst_values, dst_pos, len);
        dst_pos += len;
        cur_offset += len_u32;
        *off_slot = cur_offset.to_le_bytes();
    }

    ByteArrayGatherResult {
        count: row_count as u32,
        dst_written: dst_pos as u32,
        next_value_size: None,
    }
}

/// Repeats the single `entry` byte slice once per offset slot in `output`, filling
/// `output.values` by exponential doubling (`copy_within`, matching [`fill_fixed_width`])
/// and `output.offsets` in 8-lane blocks, stopping cleanly if `output.values` fills up.
///
/// Callers must validate `output` via `byte_array_output_value_count`.
#[must_use]
#[inline(never)]
pub(super) fn fill_repeated_byte_array(
    entry: &[u8],
    output: ByteArrayOutput<'_>,
) -> ByteArrayGatherResult {
    debug_assert_eq!(
        byte_array_output_value_count(&output),
        output.offsets.len() / 4
    );
    let count = output.offsets.len() / 4;

    let ByteArrayOutput {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
    } = output;
    let (offset_chunks, _) = dst_offsets.as_chunks_mut::<4>();
    let len = entry.len();
    let len_u32 = u32::try_from(len).unwrap_or(u32::MAX);
    if len == 0 {
        offset_chunks.fill(base_offset.to_le_bytes());
        return ByteArrayGatherResult {
            count: count as u32,
            dst_written: 0,
            next_value_size: None,
        };
    }

    let fit = (dst_values.len() / len).min(count);
    let total_bytes = fit * len;
    if fit > 0 {
        fill_repeated_bytes(&mut dst_values[..total_bytes], entry);

        let mut cur = base_offset;
        let (groups, tail) = offset_chunks[..fit].as_chunks_mut::<8>();
        for group in groups {
            *group = std::array::from_fn(|lane| {
                let n = u32::try_from(lane + 1).unwrap_or(0);
                (cur + n * len_u32).to_le_bytes()
            });
            cur += 8 * len_u32;
        }
        for off_slot in tail {
            cur += len_u32;
            *off_slot = cur.to_le_bytes();
        }
    }

    ByteArrayGatherResult {
        count: fit as u32,
        dst_written: total_bytes as u32,
        next_value_size: (fit < count).then_some(len_u32),
    }
}

/// Gathers `BYTE_ARRAY` strings for validated `indices` from power-of-two fixed 32-byte
/// slots (`short_slots`) and lengths (`short_lens`, each `<= 32`) into `output`,
/// eliminating the `[start, len]` indirection and per-entry length branch of
/// [`gather_byte_arrays`].
///
/// Callers must validate `output` via `byte_array_output_value_count`, pass matching
/// non-empty power-of-two `short_slots` and `short_lens`, and size `output.offsets` to
/// `indices.len() * 4`.
#[must_use]
#[inline(never)]
pub(super) fn gather_byte_arrays_short_slots(
    short_slots: &[[u8; SHORT_DICT_SLOT_SIZE]],
    short_lens: &[u8],
    indices: &[u32],
    output: ByteArrayOutput<'_>,
) -> ByteArrayGatherResult {
    debug_assert!(short_slots.len().is_power_of_two());
    debug_assert_eq!(short_slots.len(), short_lens.len());
    debug_assert_eq!(byte_array_output_value_count(&output), indices.len());
    let Some(mask) = short_slots.len().min(short_lens.len()).checked_sub(1) else {
        return ByteArrayGatherResult {
            count: 0,
            dst_written: 0,
            next_value_size: None,
        };
    };

    let ByteArrayOutput {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
    } = output;
    let row_count = indices.len();
    let (offset_chunks, _) = dst_offsets.as_chunks_mut::<4>();
    let mut dst_pos = 0_usize;
    let mut cur_offset = base_offset;

    for (i, (&idx, off_slot)) in indices.iter().zip(offset_chunks.iter_mut()).enumerate() {
        let slot_idx = (idx as usize) & mask;
        let len_u8 = short_lens[slot_idx];
        let len = usize::from(len_u8);
        if let Some(dst_slot) = dst_values.get_mut(dst_pos..dst_pos + SHORT_DICT_SLOT_SIZE) {
            dst_slot.copy_from_slice(&short_slots[slot_idx]);
        } else {
            if len > dst_values.len() - dst_pos {
                return ByteArrayGatherResult {
                    count: i as u32,
                    dst_written: dst_pos as u32,
                    next_value_size: Some(u32::from(len_u8)),
                };
            }
            dst_values[dst_pos..dst_pos + len].copy_from_slice(&short_slots[slot_idx][..len]);
        }
        dst_pos += len;
        cur_offset += u32::from(len_u8);
        *off_slot = cur_offset.to_le_bytes();
    }

    ByteArrayGatherResult {
        count: row_count as u32,
        dst_written: dst_pos as u32,
        next_value_size: None,
    }
}

/// Resolves a single 16-byte view template, patching `buf_idx` into bytes `8..12`
/// branchlessly when the entry is out-of-line (`len > 12`).
#[inline]
fn materialize_view(mut view: [u8; 16], buf_idx: u32) -> [u8; 16] {
    let len = u32::from_le_bytes([view[0], view[1], view[2], view[3]]);
    let cur = u32::from_le_bytes([view[8], view[9], view[10], view[11]]);
    let word2 = if len > 12 { buf_idx } else { cur };
    view[8..12].copy_from_slice(&word2.to_le_bytes());
    view
}

/// Gathers 16-byte Arrow `ByteView`s for validated `indices` from a power-of-two
/// `view_templates` table into `dst_views`, patching out-of-line entries with `buf_idx`.
///
/// # Panics
///
/// Panics if `view_templates` does not have a power-of-two length or if
/// `dst_views.len() != indices.len() * 16`.
#[inline(never)]
pub(super) fn gather_byte_views(
    view_templates: &[[u8; 16]],
    indices: &[u32],
    buf_idx: u32,
    dst_views: &mut [u8],
) {
    assert!(view_templates.len().is_power_of_two());
    assert_eq!(dst_views.len(), indices.len() * 16);
    let mask = view_templates.len() - 1;
    let (dst_slots, _) = dst_views.as_chunks_mut::<16>();
    let (idx_chunks, idx_tail) = indices.as_chunks::<8>();
    let (dst_chunks, dst_tail) = dst_slots.as_chunks_mut::<8>();

    // Templates are pre-packed with `buf_idx == 0` (which also covers inline-only
    // dictionaries, where callers pass `buf_idx == 0`), so copy 16-byte views directly
    // with no per-row length check or patching.
    if buf_idx == 0 {
        for (idxs, out) in idx_chunks.iter().zip(dst_chunks.iter_mut()) {
            for (&idx, dst_slot) in idxs.iter().zip(out.iter_mut()) {
                *dst_slot = view_templates[(idx as usize) & mask];
            }
        }
        for (&idx, out) in idx_tail.iter().zip(dst_tail.iter_mut()) {
            *out = view_templates[(idx as usize) & mask];
        }
        return;
    }

    for (idxs, out) in idx_chunks.iter().zip(dst_chunks.iter_mut()) {
        for (&idx, dst_slot) in idxs.iter().zip(out.iter_mut()) {
            *dst_slot = materialize_view(view_templates[(idx as usize) & mask], buf_idx);
        }
    }
    for (&idx, out) in idx_tail.iter().zip(dst_tail.iter_mut()) {
        *out = materialize_view(view_templates[(idx as usize) & mask], buf_idx);
    }
}

/// Fills `dst_views` with repeated copies of the 16-byte Arrow `ByteView` at validated
/// `index`, patching `buf_idx` when out-of-line.
///
/// # Panics
///
/// Panics if `view_templates` does not have a power-of-two length or if `dst_views.len()`
/// is not a multiple of 16.
pub(super) fn fill_repeated_byte_view(
    view_templates: &[[u8; 16]],
    index: u32,
    buf_idx: u32,
    dst_views: &mut [u8],
) {
    assert!(view_templates.len().is_power_of_two());
    let (dst_slots, rem) = dst_views.as_chunks_mut::<16>();
    assert_eq!(rem.len(), 0);
    let template = view_templates[(index as usize) & (view_templates.len() - 1)];
    let view = if buf_idx == 0 {
        template
    } else {
        materialize_view(template, buf_idx)
    };
    dst_slots.fill(view);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{pack_lsb_u32, unpack_groups_u32};

    #[test]
    fn codes_try_emit_packed_covers_bw_1_to_16_for_u16_and_u32() {
        for bit_width in 1_u8..=16 {
            let max_code = (1_u32 << bit_width) - 1;
            let dict_len = if bit_width == 1 { 2 } else { max_code };
            let values: Vec<u32> = (0..24)
                .map(|i| ((i * 37 + 11) % dict_len) & max_code)
                .collect();
            let packed = pack_lsb_u32(&values, bit_width);
            let mut expected_u32 = vec![0_u32; values.len()];
            unpack_groups_u32(&packed, &mut expected_u32, bit_width);

            let mut expected_2 = vec![0_u8; values.len() * 2];
            write_codes::<2>(&expected_u32, &mut expected_2);
            let mut expected_4 = vec![0_u8; values.len() * 4];
            write_codes::<4>(&expected_u32, &mut expected_4);

            for bounded in [true, false] {
                let mut dst_2 = vec![0xA5_u8; values.len() * 2];
                assert!(
                    Codes::<2>
                        .try_emit_packed(&packed, bit_width, bounded, dict_len, &mut dst_2)
                        .unwrap()
                );
                assert_eq!(
                    dst_2, expected_2,
                    "Codes<2> bw={bit_width} bounded={bounded}"
                );

                let mut dst_4 = vec![0xA5_u8; values.len() * 4];
                assert!(
                    Codes::<4>
                        .try_emit_packed(&packed, bit_width, bounded, dict_len, &mut dst_4)
                        .unwrap()
                );
                assert_eq!(
                    dst_4, expected_4,
                    "Codes<4> bw={bit_width} bounded={bounded}"
                );
            }

            if dict_len <= max_code {
                let bad_group = [0, 1, 2, dict_len, 0, 1, 2, 3];
                let bad_packed = pack_lsb_u32(&bad_group, bit_width);
                let mut dst_2 = vec![0_u8; 8 * 2];
                assert!(matches!(
                    Codes::<2>.try_emit_packed(&bad_packed, bit_width, false, dict_len, &mut dst_2),
                    Err(RleError::ValueOutOfRange { value, .. }) if value == dict_len
                ));
                let mut dst_4 = vec![0_u8; 8 * 4];
                assert!(matches!(
                    Codes::<4>.try_emit_packed(&bad_packed, bit_width, false, dict_len, &mut dst_4),
                    Err(RleError::ValueOutOfRange { value, .. }) if value == dict_len
                ));
            }
        }
    }

    #[test]
    fn gather_byte_views_fast_and_patched_paths() {
        let mut inline_view = [0_u8; 16];
        inline_view[0..4].copy_from_slice(&5_u32.to_le_bytes());
        inline_view[4..9].copy_from_slice(b"hello");
        inline_view[8..12].copy_from_slice(&0xDEAD_BEEF_u32.to_le_bytes());

        let mut outline_view = [0_u8; 16];
        outline_view[0..4].copy_from_slice(&20_u32.to_le_bytes());
        outline_view[4..8].copy_from_slice(b"long");
        outline_view[8..12].copy_from_slice(&0_u32.to_le_bytes());
        outline_view[12..16].copy_from_slice(&128_u32.to_le_bytes());

        let templates = [inline_view, outline_view, inline_view, outline_view];
        let indices: Vec<u32> = (0..19).map(|i| i % 4).collect();

        let mut dst_zero = vec![0xAA_u8; indices.len() * 16];
        gather_byte_views(&templates, &indices, 0, &mut dst_zero);
        for (i, &idx) in indices.iter().enumerate() {
            assert_eq!(&dst_zero[i * 16..(i + 1) * 16], &templates[idx as usize]);
        }

        let mut dst_patched = vec![0xAA_u8; indices.len() * 16];
        gather_byte_views(&templates, &indices, 7, &mut dst_patched);
        for (i, &idx) in indices.iter().enumerate() {
            let mut expected = templates[idx as usize];
            if idx % 2 == 1 {
                expected[8..12].copy_from_slice(&7_u32.to_le_bytes());
            }
            assert_eq!(&dst_patched[i * 16..(i + 1) * 16], &expected);
        }

        let mut rep_zero = vec![0xAA_u8; 3 * 16];
        fill_repeated_byte_view(&templates, 1, 0, &mut rep_zero);
        for chunk in rep_zero.as_chunks::<16>().0 {
            assert_eq!(chunk, &outline_view);
        }

        let mut rep_patched = vec![0xAA_u8; 3 * 16];
        fill_repeated_byte_view(&templates, 1, 9, &mut rep_patched);
        let mut expected_rep = outline_view;
        expected_rep[8..12].copy_from_slice(&9_u32.to_le_bytes());
        for chunk in rep_patched.as_chunks::<16>().0 {
            assert_eq!(chunk, &expected_rep);
        }
    }
}
