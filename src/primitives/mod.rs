//! Layer 1 low-level data primitives: bit-unpacking, bitmap manipulation, fixed-block
//! byte copies, and validity-guided spreading.
//!
//! Nothing in this module knows about Parquet pages, Thrift, metadata, or encodings;
//! it depends only on `std`.

pub(crate) mod bitmap;
pub(crate) mod bitpack;
pub(crate) mod bytes;
pub(crate) mod spread;

pub(crate) use bitmap::{
    BitCursor, BitWriter, Bits, BitsMut, ValidityWindow, copy_bits, count_ones_bits, fill_bits,
    levels_ge_mask_64, levels_ge_mask_tail, write_word_bits,
};
#[cfg(test)]
pub(crate) use bitpack::{pack_lsb_u32, pack_lsb_u64};
pub(crate) use bitpack::{
    unpack_group_padded_u8, unpack_group_padded_u32, unpack_group_padded_u64, unpack_groups_u8,
    unpack_groups_u32, unpack_groups_u64,
};
pub(crate) use bytes::{FIXED_COPY_LEN, bounded_u32, copy_bytes_slack, copy_prefix_within};
pub(crate) use spread::{
    SPREAD_PACKED, decode_dense_bit_blocks, decode_dense_blocks, for_each_valid_run, spread_bits,
    spread_mapped, spread_values, spread_values_width, spread_values_width_in_place, valid_below,
    valid_in_byte,
};
