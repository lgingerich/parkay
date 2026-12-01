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

/// What went wrong decoding a Parquet `DELTA_BINARY_PACKED` stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DeltaError {
    /// The stream ends inside its header, a block's header, or the packed deltas of a
    /// value asked for.
    #[error("the DELTA_BINARY_PACKED stream ends before its values do")]
    UnexpectedEof,
    /// A varint is longer than 10 bytes or holds more than 64 bits, or the header's block
    /// size, miniblock count, or value count holds more than 32.
    #[error("a DELTA_BINARY_PACKED header field overflows")]
    HeaderOverflow,
    /// The header's block size is not a positive multiple of 128, split into miniblocks
    /// of a multiple of 32 values each.
    #[error(
        "a DELTA_BINARY_PACKED block of {block_size} values in {miniblock_count} miniblocks \
         is not a positive multiple of 128 values in miniblocks of a multiple of 32"
    )]
    InvalidBlockShape {
        /// The block size the header gives.
        block_size: u32,
        /// The miniblocks per block the header gives.
        miniblock_count: u32,
    },
    /// A miniblock's deltas are packed wider than the values they add up to.
    #[error("a DELTA_BINARY_PACKED miniblock's bit width {bit_width} exceeds {bit_width_max}")]
    InvalidBitWidth {
        /// The miniblock's bit width.
        bit_width: u8,
        /// The width of the values: 32 or 64.
        bit_width_max: u8,
    },
    /// The first value or a block's minimum delta of a stream of 32-bit values is outside
    /// the 32-bit range.
    #[error("a DELTA_BINARY_PACKED first value or minimum delta does not fit in 32 bits")]
    ValueOverflow,
    /// The stream holds another count of values than its page reads.
    #[error("the DELTA_BINARY_PACKED stream holds {value_count} values, and its page reads {read}")]
    ValueCount {
        /// The value count the stream's header gives.
        value_count: u32,
        /// The values the page reads from it: at least this many when a read runs past
        /// the stream's end, and at most when a page of nulls has fewer rows than it.
        read: u32,
    },
}

const _: () = assert!(size_of::<DeltaError>() <= 12);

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
