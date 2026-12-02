//! Decoding kernels over plain slices.
//!
//! Every kernel is pure scalar Rust (`#![deny(unsafe_code)]`) over byte slices and plain
//! state structs, with no references kept across calls and no allocations but one: the
//! caller's buffer of a `DELTA_BYTE_ARRAY` section's previous value, which grows to the
//! longest value it holds and is reused after. Branching over page kinds and codecs lives
//! in [`crate::column`]; kernels stay small, tight loops.
//!
//! # How to read this module
//!
//! - `errors.rs`: [`RleError`], errors from malformed RLE/bit-packed hybrid streams,
//!   [`DeltaError`], from malformed `DELTA_BINARY_PACKED` streams,
//!   [`DeltaByteArrayError`], from malformed `DELTA_LENGTH_BYTE_ARRAY` and
//!   `DELTA_BYTE_ARRAY` values sections, [`AlpError`], from malformed `ALP` values
//!   sections, and [`DecimalByteArrayError`], from PLAIN `BYTE_ARRAY` decimals that
//!   cannot be converted.
//! - `alp.rs`: [`AlpDecoder`], a borrow-free `Copy` decoder of `ALP` values sections of
//!   `FLOAT` or `DOUBLE` values ([`AlpValueType`]): per-vector FOR bit-unpacking,
//!   normative two-step decimal scaling, raw IEEE-754 exception patching, and O(1) skips
//!   across vectors via the page's offset table. Errors are [`AlpError`].
//! - `bitmap.rs`: bit-level fills, shifted copies (with or without a popcount), and
//!   popcounts on Arrow bitmaps: validity, and `BOOLEAN` values ([`copy_bits`] over
//!   [`Bits`] and [`BitsMut`]).
//! - `bitpack.rs`: 8-value group bit-unpacking for bit widths `0..=32` into `u32`, and
//!   `0..=64` into `u64`.
//! - `delta_binary_packed.rs`: [`DeltaDecoder`], a borrow-free decoder of
//!   `DELTA_BINARY_PACKED` streams of `INT32` or `INT64` values ([`DeltaValueType`]):
//!   miniblocks unpacked onto the stack a run at a time and summed into the output in the
//!   values' own width, constant (bit width 0) miniblocks filled and skipped without
//!   unpacking, and skips that sum deltas without writing values. Errors are
//!   [`DeltaError`].
//! - `delta_length_byte_array.rs`: [`DeltaLengthByteArrayDecoder`], a borrow-free decoder
//!   of `DELTA_LENGTH_BYTE_ARRAY` values sections into Arrow 32-bit offsets and
//!   contiguous bytes (one copy per batch), or 16- / 32-byte little-endian decimals.
//! - `delta_byte_array.rs`: [`DeltaByteArrayDecoder`], a borrow-free decoder of
//!   `DELTA_BYTE_ARRAY` (prefix-encoded) values sections into byte arrays,
//!   `FIXED_LEN_BYTE_ARRAY` values, or 16- / 32-byte little-endian decimals, each prefix
//!   copied from the value before it in the output, the value before a call's first
//!   kept in the caller's buffer.
//! - `rle.rs`: Parquet RLE/bit-packed hybrid decoders for 1-bit streams, definition
//!   levels and `RLE` `BOOLEAN` values, into Arrow bitmaps ([`BitRleDecoder`],
//!   [`PageLevels`], which also classifies deprecated `BIT_PACKED` levels once put in
//!   the hybrid's bit order) and general `0..=32`-bit streams ([`RleDecoder`],
//!   [`RleChunk`]).
//! - `spread.rs`: spreading dense fixed-width values into sparse output rows by validity
//!   bits: [`spread_values`] for a width known at compile time (a branch-free 8-row
//!   table), [`spread_values_width`] for any width (one copy per run of valid rows), the
//!   same in place from the tail of the output ([`spread_values_width_in_place`]), and
//!   [`spread_bits`] for one-bit `BOOLEAN` values (a bit-level deposit).
//! - `byte_array.rs`: decoding, skipping, offset spreading, and UTF-8 validation for
//!   PLAIN `BYTE_ARRAY` values into Arrow 32-bit offsets and value bytes.
//! - `dictionary.rs`: power-of-two dictionary gather for fixed-width values (over
//!   `[[u8; W]]`, and `*_width` kernels for any width) and `BYTE_ARRAY` values, plus
//!   narrow code writers (`u8`/`u16`/`u32`).
//! - `byte_stream_split.rs`: decoding `BYTE_STREAM_SPLIT` values, from a start value of
//!   their streams, over `[[u8; W]]` for widths 2, 4, 8, and 16 ([`decode_byte_stream_split`]) and
//!   at a run-time width ([`decode_byte_stream_split_width`]), which also decodes valid
//!   rows straight into their places among nulls ([`spread_byte_stream_split_width`]).
//! - `convert.rs`: converting dense values to an output form other than their stored
//!   one: `INT96` to nanoseconds since the Unix epoch
//!   ([`convert_int96_to_nanoseconds`]), and big-endian decimals, of a fixed width or
//!   PLAIN `BYTE_ARRAY`, to 16- or 32-byte little-endian integers
//!   ([`convert_decimals_to_128`], [`convert_byte_array_decimals_to_128`], and their
//!   `_256` counterparts), one fixed-size load and shift per value.

mod alp;
mod bitmap;
mod bitpack;
mod byte_array;
mod byte_stream_split;
mod convert;
mod delta_binary_packed;
mod delta_byte_array;
mod delta_length_byte_array;
mod dictionary;
mod errors;
mod rle;
mod spread;

#[cfg(test)]
pub(crate) use alp::test_support as alp_test_support;
pub use alp::{AlpDecoder, AlpValueType};
pub use bitmap::{Bits, BitsMut, copy_bits, count_ones_bits, fill_bits};
#[cfg(feature = "internals")]
pub use bitpack::{unpack_groups_u32, unpack_groups_u64};
pub use byte_array::{
    ByteArrayDecoded, ByteArrayOutput, ByteArrayTruncated, ValidityWindow,
    decode_plain_byte_arrays, fill_offsets, skip_plain_byte_arrays, spread_offsets_in_place,
    validate_utf8_byte_arrays,
};
pub use byte_stream_split::{
    decode_byte_stream_split, decode_byte_stream_split_width, spread_byte_stream_split_width,
};
pub use convert::{
    INT96_SIZE, convert_byte_array_decimals_to_128, convert_byte_array_decimals_to_256,
    convert_decimals_to_128, convert_decimals_to_256, convert_int96_to_nanoseconds,
};
#[cfg(test)]
pub(crate) use delta_binary_packed::test_support as delta_test_support;
pub use delta_binary_packed::{DeltaDecoder, DeltaValueType};
pub use delta_byte_array::DeltaByteArrayDecoder;
pub use delta_length_byte_array::DeltaLengthByteArrayDecoder;
pub use dictionary::{
    ByteArrayGatherResult, DICT_VALUE_PAD, INDEX_BLOCK_LEN, SHORT_DICT_MAX_ENTRIES,
    SHORT_DICT_SLOT_SIZE, fill_codes, fill_fixed, fill_fixed_width, gather_byte_arrays,
    gather_byte_arrays_repeated, gather_byte_arrays_short_slots, gather_fixed, gather_fixed_width,
    spread_codes, spread_gather_fixed_width, write_codes,
};
pub use errors::{AlpError, DecimalByteArrayError, DeltaByteArrayError, DeltaError, RleError};
pub use rle::{BitRleDecoder, PageLevels, RleChunk, RleDecoder};
pub use spread::{spread_bits, spread_values, spread_values_width, spread_values_width_in_place};
