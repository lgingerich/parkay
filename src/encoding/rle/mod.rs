//! Parquet RLE/bit-packed hybrid decoding over one run core ([`core`]), with a thin
//! front end per symbol width:
//! - [`BitRleDecoder`]: 1-bit streams (flat definition levels and `RLE` `BOOLEAN`
//!   values) decoded straight into a bitmap with a count of `1`s.
//! - [`ByteRleDecoder`]: `2..=8`-bit streams walked as [`ByteRun`]s, and
//!   [`BitPackedMsb`] for deprecated V1 `BIT_PACKED` streams in the same form.
//! - [`IntRleDecoder`] / [`RleChunk`]: `0..=32`-bit streams of dictionary indices.
//! - [`RleBooleanCursor`]: per-page cursor for `RLE`-encoded `BOOLEAN` values sections.
//!
//! What a symbol means (a definition level, its maximum, the validity it gives) is the
//! caller's: these decoders return what the stream holds.

mod bit;
mod bit_packed_msb;
mod boolean;
mod byte;
mod core;
mod int;
#[cfg(test)]
pub(crate) mod tests;

pub(crate) use bit::BitRleDecoder;
pub(crate) use bit_packed_msb::BitPackedMsb;
pub(crate) use boolean::RleBooleanCursor;
pub(crate) use byte::{ByteRleDecoder, ByteRun, ByteRunSink, compact_plane};
pub(crate) use int::{IntRleDecoder, RleChunk};

/// Minimum bit width (`0..=8`) needed to represent `0..=max_value`.
#[must_use]
pub(crate) const fn bit_width_for_max(max_value: u8) -> u8 {
    match max_value {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        8..=15 => 4,
        16..=31 => 5,
        32..=63 => 6,
        64..=127 => 7,
        128..=255 => 8,
    }
}
