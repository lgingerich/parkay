//! Wire-level Parquet encoding decoder errors.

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
        /// A `u64`: the values read before plus a read's count can pass a `u32`.
        read: u64,
    },
}

const _: () = assert!(size_of::<DeltaError>() <= 16);

/// What went wrong decoding a Parquet `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY`
/// values section beyond its `DELTA_BINARY_PACKED` length streams (which report
/// [`DeltaError`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DeltaByteArrayError {
    /// A `DELTA_BYTE_ARRAY` section's prefix and suffix length streams hold different
    /// counts of values.
    #[error(
        "the DELTA_BYTE_ARRAY prefix lengths hold {prefix_count} values, and its suffix \
         lengths {suffix_count}"
    )]
    LengthCounts {
        /// The value count of the prefix lengths stream's header.
        prefix_count: u32,
        /// The value count of the suffix lengths stream's header.
        suffix_count: u32,
    },
    /// A value length, or a prefix or suffix length, is negative.
    #[error("a delta byte-array length {length} is negative")]
    NegativeLength {
        /// The negative length decoded from the stream.
        length: i32,
    },
    /// A `DELTA_BYTE_ARRAY` prefix is longer than the value before it.
    #[error(
        "a DELTA_BYTE_ARRAY prefix of {prefix_size} bytes is longer than the {previous_size} \
         bytes of the value before it"
    )]
    PrefixTooLong {
        /// The prefix length decoded from the stream.
        prefix_size: u32,
        /// The byte length of the value before it (0 before the first value).
        previous_size: u32,
    },
    /// A `DELTA_BYTE_ARRAY` value of a `FIXED_LEN_BYTE_ARRAY` is not the type's length.
    #[error("a DELTA_BYTE_ARRAY fixed-length value has {found} bytes, expected {expected}")]
    FixedValueSize {
        /// The type's length.
        expected: u32,
        /// The value's length (`prefix + suffix`).
        found: u32,
    },
    /// A rebuilt `DELTA_BYTE_ARRAY` value (`prefix + suffix`) exceeds `i32::MAX` bytes,
    /// which 32-bit Arrow offsets cannot represent.
    #[error(
        "a DELTA_BYTE_ARRAY value of {size} bytes exceeds the {} limit",
        i32::MAX
    )]
    ValueTooLarge {
        /// The rebuilt value's length in bytes (`prefix + suffix`).
        size: u32,
    },
    /// The section ends before the value bytes its lengths add up to.
    #[error("the delta byte-array values end before the bytes their lengths add up to")]
    Truncated,
}

const _: () = assert!(size_of::<DeltaByteArrayError>() <= 12);

/// What went wrong decoding a Parquet `ALP` values section of `FLOAT` or `DOUBLE` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum AlpError {
    /// The section ends inside its header, offset table, or a vector's metadata.
    #[error("the ALP values section ends before its header or vectors finish")]
    UnexpectedEof,
    /// The values section is longer than `u32::MAX` bytes, past what 32-bit vector offsets
    /// can address.
    #[error("the ALP values section exceeds {} bytes", u32::MAX)]
    StreamTooLarge,
    /// The header names a compression mode other than `0` (ALP).
    #[error("ALP compression mode {mode} is not supported (expected 0)")]
    UnsupportedCompressionMode {
        /// The compression mode byte in the header.
        mode: u8,
    },
    /// The header names an integer encoding other than `0` (FOR + bit-packing).
    #[error("ALP integer encoding {encoding} is not supported (expected 0)")]
    UnsupportedIntegerEncoding {
        /// The integer encoding byte in the header.
        encoding: u8,
    },
    /// The header's `log_vector_size` is outside the inclusive range `3..=15`.
    #[error("ALP log_vector_size {log_vector_size} is outside 3..=15")]
    InvalidLogVectorSize {
        /// The `log_vector_size` byte in the header.
        log_vector_size: u8,
    },
    /// The header's signed element count is negative.
    #[error("ALP element count {count} is negative")]
    NegativeElementCount {
        /// The negative element count in the header.
        count: i32,
    },
    /// A vector offset is out of bounds, non-monotonic, or not contiguous with the
    /// preceding vector.
    #[error("ALP vector {vector_index} offset {offset} is out of bounds or not contiguous")]
    InvalidVectorOffset {
        /// Index of the vector in the offset table.
        vector_index: u32,
        /// The invalid byte offset relative to the offset table.
        offset: u32,
    },
    /// A vector's decimal exponent exceeds the maximum for its floating-point type (`10`
    /// for `FLOAT`, `18` for `DOUBLE`).
    #[error("ALP exponent {exponent} exceeds maximum {exponent_max}")]
    InvalidExponent {
        /// The exponent byte in the vector's `AlpInfo`.
        exponent: u8,
        /// The highest exponent allowed for the type: `10` or `18`.
        exponent_max: u8,
    },
    /// A vector's decimal factor exceeds its exponent.
    #[error("ALP factor {factor} exceeds exponent {exponent}")]
    InvalidFactor {
        /// The factor byte in the vector's `AlpInfo`.
        factor: u8,
        /// The exponent byte in the vector's `AlpInfo`.
        exponent: u8,
    },
    /// A vector declares more exceptions than it holds elements.
    #[error("ALP vector declares {exception_count} exceptions for {vector_len} elements")]
    TooManyExceptions {
        /// The exception count in the vector's `AlpInfo`.
        exception_count: u16,
        /// The number of elements in the vector.
        vector_len: u16,
    },
    /// A vector's packed delta bit width exceeds the width of its type (`32` for `FLOAT`,
    /// `64` for `DOUBLE`).
    #[error("ALP bit width {bit_width} exceeds {bit_width_max}")]
    InvalidBitWidth {
        /// The bit width byte in the vector's `ForInfo`.
        bit_width: u8,
        /// The width of the values: `32` or `64`.
        bit_width_max: u8,
    },
    /// A vector's byte span in the section does not match the size its metadata declares.
    #[error("ALP vector has {found} bytes, expected {expected}")]
    VectorSizeMismatch {
        /// Expected stored byte size of the vector.
        expected: u32,
        /// Actual byte span given by the offset table (or end of section).
        found: u32,
    },
    /// An exception position is outside the vector's element range.
    #[error("ALP exception position {position} is out of bounds for vector length {vector_len}")]
    ExceptionOutOfBounds {
        /// The out-of-bounds exception index.
        position: u16,
        /// The number of elements in the vector.
        vector_len: u16,
    },
    /// The section holds another count of values than its page reads.
    #[error("the ALP values section holds {value_count} values, and its page reads {read}")]
    ValueCount {
        /// The element count the ALP header gives.
        value_count: u32,
        /// The values the page reads from it. A `u64`: the values read before plus a
        /// read's count can pass a `u32`.
        read: u64,
    },
}

const _: () = assert!(size_of::<AlpError>() <= 16);

/// What went wrong decoding a Parquet `FRSE` values section of `BYTE_ARRAY` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum FrseError {
    /// The section ends before its header or payload finishes.
    #[error("the FRSE values section is truncated")]
    Truncated,
    /// The FRSE block header magic, version, flags, or directory is invalid.
    #[error("the FRSE values section has an invalid header")]
    InvalidHeader,
    /// The FRSE block payload failed structural, checksum, or bounds validation.
    #[error("the FRSE values section is corrupt")]
    CorruptBlock,
    /// The FRSE block's row count disagrees with what its page reads.
    #[error("the FRSE values section holds {value_count} values, and its page reads {read}")]
    ValueCount {
        /// The row count the FRSE header gives.
        value_count: u32,
        /// The values the page reads from it.
        read: u64,
    },
}

const _: () = assert!(size_of::<FrseError>() <= 16);
