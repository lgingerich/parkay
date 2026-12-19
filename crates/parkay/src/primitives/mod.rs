//! Layer 1 low-level data primitives: bit-unpacking, bitmap manipulation, fixed-block
//! byte copies, and validity-guided spreading.
//!
//! Nothing in this module knows about Parquet pages, Thrift, metadata, or encodings;
//! it depends only on `std`.

pub(crate) mod bitmap;
pub(crate) mod bitpack;
pub(crate) mod bytes;
pub(crate) mod float16;
pub(crate) mod spread;
pub(crate) mod varint;

pub(crate) use bitmap::{
    BITS_AT_WINDOW, BitCursor, BitMaskSlice, Bits, BitsMut, SelectionStats, and_bits_in_place,
    and_bits_word, any_bit_set, bits_at, bytes_ge_mask_64, bytes_ge_mask_tail, clear_first_n_ones,
    compact_bits, compress_bits, copy_bits, count_ones_bits, fill_bits, fill_bits_preserving,
    keep_first_n_ones, next_bit_run, not_bits_in_place, or_bits_in_place, select_bit,
    select_nth_one, selection_stats, write_word_bits,
};
pub(crate) use bitpack::{
    eval_packed_bitset128_u32, eval_packed_eq_u32, gather_packed_small_dict, unpack_alp_f32,
    unpack_alp_f64, unpack_delta_prefix_sum_u32, unpack_delta_prefix_sum_u64, unpack_group_padded,
    unpack_groups_checked_le_bytes_u16, unpack_groups_checked_le_bytes_u32,
    unpack_groups_checked_u8, unpack_groups_checked_u32, unpack_groups_le_bytes_u16,
    unpack_groups_le_bytes_u32, unpack_groups_u8, unpack_groups_u32, unpack_groups_u64,
    unpack_u8_ge_mask, unpack_u8_ge_mask_checked,
};
#[cfg(test)]
pub(crate) use bitpack::{pack_lsb_u32, pack_lsb_u64};
#[expect(
    unused_imports,
    reason = "Phase 1 u16 lane API re-exported for upcoming phases"
)]
pub(crate) use bitpack::{unpack_groups_checked_u16, unpack_groups_u16};
pub(crate) use bytes::{FIXED_COPY_LEN, copy_bytes_slack, copy_prefix_within};
pub(crate) use spread::{
    SPREAD_PACKED, for_each_set_run, spread_bits, spread_mapped, spread_values,
    spread_values_width, spread_values_width_in_place, valid_below, valid_in_byte,
};
