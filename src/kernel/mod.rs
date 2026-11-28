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
//! - `rle.rs`: the Parquet RLE/bit-packed hybrid decoder for 1-bit definition levels
//!   ([`BitRleDecoder`], [`PageLevels`]).
//! - `spread.rs`: spreading dense PLAIN fixed-width values into sparse output rows by
//!   validity bits ([`spread_values`]).

mod bitmap;
mod errors;
mod rle;
mod spread;

pub use bitmap::fill_bits;
#[cfg(feature = "internals")]
pub use bitmap::{copy_bits_and_count_ones, count_ones_bits};
pub use errors::RleError;
pub use rle::{BitRleDecoder, PageLevels};
pub use spread::spread_values;
