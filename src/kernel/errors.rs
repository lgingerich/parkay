//! Errors from decoding encoded data blocks in [`crate::kernel`].

use thiserror::Error;

/// What went wrong decoding a Parquet RLE/bit-packed hybrid stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum RleError {
    /// The stream ended inside a run header or before a run held enough bytes.
    #[error("the RLE/bit-packed stream ends before its runs finish")]
    UnexpectedEof,
    /// A run header varint exceeded 32 bits, or a bit-packed run's value count overflowed.
    #[error("an RLE/bit-packed run header overflows 32 bits")]
    HeaderOverflow,
    /// A stream declared a bit width greater than 32.
    #[error("RLE/bit-packed bit width {bit_width} exceeds 32")]
    InvalidBitWidth {
        /// The invalid bit width declared by the stream.
        bit_width: u8,
    },
    /// A decoded value exceeded the maximum allowed by the column or stream.
    #[error("decoded RLE value {value} exceeds maximum {max}")]
    ValueOutOfRange {
        /// The invalid value decoded from the stream.
        value: u32,
        /// The highest value allowed.
        max: u32,
    },
}

const _: () = assert!(size_of::<RleError>() <= 12);

/// What went wrong converting PLAIN `BYTE_ARRAY` decimals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum DecimalByteArrayError {
    /// The input ended inside a length prefix, or before a value held as many bytes as
    /// its length prefix declared.
    #[error("the PLAIN byte arrays end inside a value")]
    Truncated,
    /// A value is longer than the integer it converts to.
    #[error("a decimal of {value_size} bytes is wider than its output")]
    TooWide {
        /// The value's length in bytes.
        value_size: u32,
    },
}
