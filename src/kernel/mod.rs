//! Decoding kernels over plain slices.
//!
//! Every kernel is pure scalar Rust (`#![deny(unsafe_code)]`) over byte slices and plain
//! state structs, with no references kept across calls and no allocations. Branching over
//! page kinds and codecs lives in [`crate::column`]; kernels stay small, tight loops.
//!
//! # How to read this module
//!
//! - `errors.rs`: [`RleError`], errors from malformed RLE/bit-packed hybrid streams.
//! - `bitmap.rs`: bit-level fills, shifted copies fused with popcount, and popcounts on
//!   Arrow validity bitmaps.
//! - `bitpack.rs`: 8-value group bit-unpacking for bit widths `0..=32`.
//! - `rle.rs`: Parquet RLE/bit-packed hybrid decoders for 1-bit definition levels
//!   ([`BitRleDecoder`], [`PageLevels`]) and general `0..=32`-bit streams
//!   ([`RleDecoder`], [`RleChunk`]).
//! - `spread.rs`: spreading dense fixed-width values into sparse output rows by validity
//!   bits ([`spread_values`]).
//! - `byte_array.rs`: decoding, skipping, offset spreading, and UTF-8 validation for
//!   PLAIN `BYTE_ARRAY` values into Arrow 32-bit offsets and value bytes.
//! - `dictionary.rs`: power-of-two dictionary gather for fixed-width and `BYTE_ARRAY`
//!   values, plus narrow code writers (`u8`/`u16`/`u32`).

mod bitmap;
mod bitpack;
mod byte_array;
mod dictionary;
mod errors;
mod rle;
mod spread;

#[cfg(feature = "internals")]
pub use bitmap::copy_bits_and_count_ones;
pub use bitmap::{count_ones_bits, fill_bits};
#[cfg(feature = "internals")]
pub use bitpack::unpack_groups_u32;
pub use byte_array::{
    ByteArrayDecoded, ByteArrayTruncated, ValidityWindow, decode_plain_byte_arrays,
    decode_plain_byte_arrays_nullable, fill_offsets, skip_plain_byte_arrays,
    spread_offsets_in_place, validate_utf8_byte_arrays,
};
#[cfg(feature = "internals")]
pub use dictionary::DICT_VALUE_PAD;
pub use dictionary::{
    ByteArrayDictError, ByteArrayGatherResult, INDEX_BLOCK_LEN, SHORT_DICT_MAX_ENTRIES,
    SHORT_DICT_SLOT_SIZE, decode_byte_array_dict, fill_codes_u8, fill_codes_u16, fill_codes_u32,
    fill_fixed, find_nth_valid_row, gather_byte_arrays, gather_byte_arrays_repeated,
    gather_byte_arrays_short_slots, gather_byte_arrays_short_slots_repeated, gather_fixed,
    spread_codes_u8, spread_codes_u16, spread_codes_u32, write_codes_u8, write_codes_u16,
    write_codes_u32,
};
pub use errors::RleError;
pub use rle::{BitRleDecoder, PageLevels, RleChunk, RleDecoder};
pub use spread::spread_values;
