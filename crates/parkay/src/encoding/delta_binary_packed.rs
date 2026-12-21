//! Decoding Parquet `DELTA_BINARY_PACKED` streams and pages of 32- and 64-bit integers.
//!
//! A stream is a header, `<block size> <miniblocks per block> <value count> <first
//! value>` (ULEB128 varints, the first value zigzag-encoded), then blocks of `<min delta>
//! <one bit-width byte per miniblock> <miniblocks>`. A miniblock holds its values' deltas
//! less the block's min delta, bit-packed in 8-value groups as the RLE/bit-packed hybrid
//! packs them. Each value is the one before it plus the min delta plus its packed delta,
//! wrapping in the values' own width.
//!
//! [`DeltaDecoder`] keeps only positions, counts, and the last value, so it is `Copy` and
//! a read may stop anywhere. An 8-value group always ends on a byte, so a read that stops
//! inside one leaves the position at its start, and the next read unpacks it again and
//! drops the values already read. Whole groups are unpacked a run at a time (one width
//! dispatch per run) onto the stack, then summed into the output; a miniblock of bit
//! width 0 is a constant delta, filled without unpacking and skipped in O(1).

use fearless_simd::{Level, dispatch, prelude::*, u8x16, u32x4, u64x2};

use crate::encoding::ScalarCompareOp;
use crate::errors::DeltaError;
use crate::primitives::varint::{
    Uleb128, VarintError, read_uleb128, write_uleb128_u32, write_zigzag_i32, write_zigzag_i64,
};
use crate::primitives::{
    BitsMut, PackedU32Sink, PackedU32SinkFactory, PackedU64Sink, PackedU64SinkFactory,
    and_bits_word, any_bit_set, drive_packed_u32, drive_packed_u64, fill_bits_preserving,
    pack_groups_u32, pack_groups_u64, unpack_group_padded, unpack_groups_u32, unpack_groups_u64,
};

/// Values in a bit-packed group: 8, so a group of any bit width ends on a byte.
const GROUP_VALUE_COUNT: usize = 8;

// Miniblocks hold a multiple of 32 values, so every one starts on a group.
const _: () = assert!(32 % GROUP_VALUE_COUNT == 0);

/// Deltas unpacked onto the stack at a time: 1 KiB of 64-bit deltas, and a whole
/// miniblock of the 32 or 64 values every known writer puts in one.
const UNPACK_VALUE_COUNT: usize = 128;

/// The values of a `DELTA_BINARY_PACKED` stream: the physical types that allow the
/// encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeltaValueType {
    /// `INT32`: 4-byte values, deltas of up to 32 bits.
    Int32,
    /// `INT64`: 8-byte values, deltas of up to 64 bits.
    Int64,
}

impl DeltaValueType {
    /// Bytes in one value as written out: 4 or 8.
    #[must_use]
    pub(crate) const fn value_size(self) -> usize {
        match self {
            Self::Int32 => 4,
            Self::Int64 => 8,
        }
    }
}

/// Typed integer comparison operator for `DELTA_BINARY_PACKED` encoded pushdown.
#[derive(Debug, Clone, Copy)]
pub(crate) enum DeltaCompareOp {
    Int32(ScalarCompareOp<i32>),
    UInt32(ScalarCompareOp<u32>),
    Int64(ScalarCompareOp<i64>),
    UInt64(ScalarCompareOp<u64>),
}

/// Stateful, borrow-free decoder of one `DELTA_BINARY_PACKED` stream.
///
/// Holds no per-block arrays: a miniblock's bit width is read from the stream as the
/// miniblock is reached, and the number of miniblocks in a block, which the format does
/// not bound, costs nothing but the bytes of their widths.
///
/// After any decoding or skipping method returns `Err`, the decoder's state is
/// unspecified; callers that need to retry or inspect partial progress must copy it
/// beforehand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeltaDecoder {
    /// Byte offset of the next group of packed deltas to read (the start of a group a read
    /// stopped inside), or of the next block once a block's needed miniblocks are read.
    position: u32,
    /// Values in the stream, as its header gives.
    value_count: u32,
    /// Values not yet read or skipped, the first value's included.
    value_count_left: u32,
    /// Values in each miniblock: a positive multiple of 32.
    miniblock_value_count: u32,
    /// Miniblocks in each block.
    miniblock_count: u32,
    /// Index in its block of the current miniblock, or `miniblock_count` before the first
    /// block.
    miniblock_index: u32,
    /// Values of the current miniblock not yet read or skipped.
    miniblock_value_count_left: u32,
    /// Byte offset of the current block's bit widths.
    bit_widths_position: u32,
    /// The current miniblock's bit width, checked against the values' width.
    bit_width: u8,
    value_type: DeltaValueType,
    /// The current block's min delta, as the values' bits (zero-extended for `INT32`).
    min_delta: u64,
    /// The last value read or skipped, or the first value until it is read.
    last_value: u64,
}

const _: () = assert!(size_of::<DeltaDecoder>() <= 56);

impl DeltaDecoder {
    /// The decoder of a stream of `value_type` values that holds none: what an empty
    /// `input` gives [`Self::new`].
    #[must_use]
    pub(crate) const fn empty(value_type: DeltaValueType) -> Self {
        Self {
            position: 0,
            value_count: 0,
            value_count_left: 0,
            miniblock_value_count: 0,
            miniblock_count: 0,
            miniblock_index: 0,
            miniblock_value_count_left: 0,
            bit_widths_position: 0,
            bit_width: 0,
            value_type,
            min_delta: 0,
            last_value: 0,
        }
    }

    /// A decoder at the first value of `input`, a stream of `value_type` values, its
    /// header checked.
    ///
    /// An empty `input` holds no values: a page of nothing but nulls may store none.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaError`] if the header is truncated, overflows, gives a block shape
    /// the format does not allow, or a first value outside a 32-bit stream's range.
    pub(crate) fn new(input: &[u8], value_type: DeltaValueType) -> Result<Self, DeltaError> {
        match value_type {
            DeltaValueType::Int32 => Self::new_typed::<u32>(input, value_type),
            DeltaValueType::Int64 => Self::new_typed::<u64>(input, value_type),
        }
    }

    fn new_typed<T: DeltaInt>(
        input: &[u8],
        value_type: DeltaValueType,
    ) -> Result<Self, DeltaError> {
        let empty = Self::empty(value_type);
        if input.is_empty() {
            return Ok(empty);
        }
        // Every position in the stream then fits a `u32`.
        if u32::try_from(input.len()).is_err() {
            return Err(DeltaError::HeaderOverflow);
        }
        let mut position = 0_usize;
        let block_size = read_header_count(input, &mut position)?;
        let miniblock_count = read_header_count(input, &mut position)?;
        let value_count = read_header_count(input, &mut position)?;
        let first_value = T::from_header(read_zigzag(input, &mut position)?)?;
        let miniblock_value_count = miniblock_value_count(block_size, miniblock_count)?;
        Ok(Self {
            position: u32::try_from(position).unwrap_or(u32::MAX),
            value_count,
            value_count_left: value_count,
            miniblock_value_count,
            miniblock_count,
            miniblock_index: miniblock_count,
            last_value: first_value.to_bits(),
            ..empty
        })
    }

    /// Values in the stream, as its header gives.
    #[must_use]
    pub(crate) const fn value_count(&self) -> u32 {
        self.value_count
    }

    /// The type of the stream's values.
    #[must_use]
    pub(crate) const fn value_type(&self) -> DeltaValueType {
        self.value_type
    }

    /// Values not yet read or skipped.
    #[must_use]
    pub(crate) const fn value_count_left(&self) -> u32 {
        self.value_count_left
    }

    /// Checks that every value of the stream was read or skipped, as a page's last row
    /// requires of the stream of its values.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaError::ValueCount`] if any value is left.
    pub(crate) const fn check_values_read(&self) -> Result<(), DeltaError> {
        if self.value_count_left > 0 {
            return Err(DeltaError::ValueCount {
                value_count: self.value_count,
                read: (self.value_count - self.value_count_left) as u64,
            });
        }
        Ok(())
    }

    /// The bytes of the stream through the end of the miniblock the next value is in, or
    /// through the last group read when none is: once every value is read, where the
    /// stream ends. A writer pads the last miniblock to its full size, which this counts;
    /// one that does not ends its stream before this.
    #[must_use]
    pub(crate) const fn size_read(&self) -> u64 {
        let position = self.position as u64;
        if self.miniblock_value_count_left == 0 {
            return position;
        }
        let consumed = self.miniblock_value_count - self.miniblock_value_count_left;
        // `position` is the start of the 8-value group holding the next value.
        let group_start = consumed - consumed % 8;
        let groups_left = (self.miniblock_value_count - group_start) / 8;
        position + groups_left as u64 * self.bit_width as u64
    }

    /// Byte offset inside `input` where this freshly created stream ends, found by
    /// stepping over block headers and active miniblocks without unpacking any deltas.
    ///
    /// Used by `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY` to locate the section
    /// following a length stream. Unused trailing miniblocks in the last block are not
    /// validated and add no bytes, per the Parquet specification.
    ///
    /// Creates a decoder at the first value of `input` and scans its block headers to
    /// return `(decoder, end_offset)` — the byte offset past the last active miniblock,
    /// without unpacking any delta.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaError`] if the header or any block header is malformed, truncated,
    /// or has an out-of-range bit width or min delta.
    pub(super) fn new_with_end_offset(
        input: &[u8],
        value_type: DeltaValueType,
    ) -> Result<(Self, u32), DeltaError> {
        let decoder = Self::new(input, value_type)?;
        let end = match decoder.value_type {
            DeltaValueType::Int32 => decoder.end_offset_typed::<u32>(input)?,
            DeltaValueType::Int64 => decoder.end_offset_typed::<u64>(input)?,
        };
        Ok((decoder, end))
    }

    fn end_offset_typed<T: DeltaInt>(&self, input: &[u8]) -> Result<u32, DeltaError> {
        debug_assert_eq!(self.value_count_left, self.value_count);
        if self.value_count <= 1 {
            return Ok(self.position);
        }
        let mut position = self.position as usize;
        // The header holds the first value; the blocks hold the rest.
        let mut value_count_left = self.value_count - 1;
        // `miniblock_value_count * miniblock_count == block_size`, which fit a `u32`.
        let block_value_count = self.miniblock_value_count * self.miniblock_count;
        let miniblock_group_count = self.miniblock_value_count as usize / GROUP_VALUE_COUNT;
        // Bounded: each pass reads a block header of at least 2 bytes, and takes at least
        // one value off `value_count_left`.
        while value_count_left > 0 {
            let (_, widths_end) = self.read_block_header::<T>(input, &mut position)?;
            let block_values = value_count_left.min(block_value_count);
            // A writer pads only the miniblocks holding values: the widths of the others
            // are arbitrary, and they take no bytes.
            let active_count = block_values.div_ceil(self.miniblock_value_count) as usize;
            let mut data_size = 0_usize;
            for &bit_width in &input[position..position + active_count] {
                check_bit_width::<T>(bit_width)?;
                // Checked: a 32-bit `usize` overflows at a miniblock of 2^31 values.
                data_size = usize::from(bit_width)
                    .checked_mul(miniblock_group_count)
                    .and_then(|miniblock_size| data_size.checked_add(miniblock_size))
                    .ok_or(DeltaError::UnexpectedEof)?;
            }
            position = widths_end
                .checked_add(data_size)
                .filter(|&end| end <= input.len())
                .ok_or(DeltaError::UnexpectedEof)?;
            value_count_left -= block_values;
        }
        // `position <= input.len() <= u32::MAX` (`Self::new`).
        Ok(u32::try_from(position).unwrap_or(u32::MAX))
    }

    /// Reads the header of the block at `*position` of `input`: its min delta, which must
    /// fit the values, and the bit widths of all its miniblocks, which must all be in
    /// `input`. Leaves `*position` at the first bit width, and returns the min delta and
    /// the offset past the last.
    fn read_block_header<T: DeltaInt>(
        &self,
        input: &[u8],
        position: &mut usize,
    ) -> Result<(T, usize), DeltaError> {
        let min_delta = T::from_header(read_zigzag(input, position)?)?;
        // Every miniblock's width is stored, needed or not.
        let widths_end = position
            .checked_add(self.miniblock_count as usize)
            .filter(|&end| end <= input.len())
            .ok_or(DeltaError::UnexpectedEof)?;
        Ok((min_delta, widths_end))
    }

    /// Whether the first value, which the header holds, is still to be read.
    const fn is_first_pending(&self) -> bool {
        self.value_count_left == self.value_count && self.value_count > 0
    }

    /// Decodes the next values of `input` into `dst`, as many as it holds of 4- or 8-byte
    /// little-endian values (the stream's value type).
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` is not a multiple of [`DeltaValueType::value_size`].
    ///
    /// # Errors
    ///
    /// Returns [`DeltaError`] if the stream holds fewer values than asked for, is
    /// truncated, or gives a miniblock a bit width wider than its values.
    pub(crate) fn decode(&mut self, input: &[u8], dst: &mut [u8]) -> Result<(), DeltaError> {
        match self.value_type {
            DeltaValueType::Int32 => {
                let (values, rest) = dst.as_chunks_mut::<4>();
                assert_eq!(rest.len(), 0);
                let count = values.len();
                self.drive_typed::<u32, _>(input, count, &mut WriteValues { dst: values })
            }
            DeltaValueType::Int64 => {
                let (values, rest) = dst.as_chunks_mut::<8>();
                assert_eq!(rest.len(), 0);
                let count = values.len();
                self.drive_typed::<u64, _>(input, count, &mut WriteValues { dst: values })
            }
        }
    }

    /// Decodes the next `INT32` values of `input` directly into 1-byte (`INT_8`/`UINT_8`)
    /// little-endian slots in `dst`, avoiding an intermediate 4-byte staging pass.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaError`] as [`Self::decode`] does.
    pub(crate) fn decode_narrow_1(
        &mut self,
        input: &[u8],
        dst: &mut [u8],
    ) -> Result<(), DeltaError> {
        debug_assert_eq!(self.value_type, DeltaValueType::Int32);
        let (values, _) = dst.as_chunks_mut::<1>();
        let count = values.len();
        self.drive_typed::<u32, _>(input, count, &mut WriteValues { dst: values })
    }

    /// Decodes the next `INT32` values of `input` directly into 2-byte (`INT_16`/`UINT_16`)
    /// little-endian slots in `dst`, avoiding an intermediate 4-byte staging pass.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` is not a multiple of 2.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaError`] as [`Self::decode`] does.
    pub(crate) fn decode_narrow_2(
        &mut self,
        input: &[u8],
        dst: &mut [u8],
    ) -> Result<(), DeltaError> {
        debug_assert_eq!(self.value_type, DeltaValueType::Int32);
        let (values, rest) = dst.as_chunks_mut::<2>();
        assert_eq!(rest.len(), 0);
        let count = values.len();
        self.drive_typed::<u32, _>(input, count, &mut WriteValues { dst: values })
    }

    /// Passes over the next `count` values of `input`, summing their deltas to keep the
    /// last value without writing any.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaError`] as [`Self::decode`] does.
    pub(crate) fn skip(&mut self, input: &[u8], count: u32) -> Result<(), DeltaError> {
        match self.value_type {
            DeltaValueType::Int32 => {
                self.drive_typed::<u32, _>(input, count as usize, &mut SumValues)
            }
            DeltaValueType::Int64 => {
                self.drive_typed::<u64, _>(input, count as usize, &mut SumValues)
            }
        }
    }

    /// Evaluates `op` directly on `DELTA_BINARY_PACKED` miniblocks over `count` values,
    /// combining the result into `selection` in place with bitwise AND.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaError`] as [`Self::decode`] does.
    pub(crate) fn eval(
        &mut self,
        input: &[u8],
        op: DeltaCompareOp,
        selection: BitsMut<'_>,
        count: u32,
    ) -> Result<(), DeltaError> {
        match op {
            DeltaCompareOp::Int32(op) => {
                debug_assert_eq!(self.value_type, DeltaValueType::Int32);
                self.eval_typed::<i32>(input, op, selection, count)
            }
            DeltaCompareOp::UInt32(op) => {
                debug_assert_eq!(self.value_type, DeltaValueType::Int32);
                self.eval_typed::<u32>(input, op, selection, count)
            }
            DeltaCompareOp::Int64(op) => {
                debug_assert_eq!(self.value_type, DeltaValueType::Int64);
                self.eval_typed::<i64>(input, op, selection, count)
            }
            DeltaCompareOp::UInt64(op) => {
                debug_assert_eq!(self.value_type, DeltaValueType::Int64);
                self.eval_typed::<u64>(input, op, selection, count)
            }
        }
    }

    #[inline(never)]
    fn eval_typed<V: DeltaEvalInt>(
        &mut self,
        input: &[u8],
        op: ScalarCompareOp<V>,
        selection: BitsMut<'_>,
        count: u32,
    ) -> Result<(), DeltaError> {
        let mut sink = EvalSink::<V>::new(op, selection);
        self.drive_typed::<V::Wire, _>(input, count as usize, &mut sink)
    }

    #[inline]
    fn drive_typed<T: DeltaInt, S: DeltaSink<T>>(
        &mut self,
        input: &[u8],
        count: usize,
        sink: &mut S,
    ) -> Result<(), DeltaError> {
        let count = self.take_count(count)?;
        let mut rest = count;
        if self.is_first_pending() && rest > 0 {
            sink.first_value(T::from_bits(self.last_value));
            rest -= 1;
        }
        // Zeroed once a call rather than once a miniblock.
        let mut deltas = [T::default(); UNPACK_VALUE_COUNT];
        // Each pass consumes at least one value.
        while rest > 0 {
            if self.miniblock_value_count_left == 0 {
                self.next_miniblock::<T>(input)?;
            }
            let take = rest.min(self.miniblock_value_count_left);
            self.walk_miniblock::<T, _>(input, take as usize, sink, &mut deltas)?;
            rest -= take;
        }
        sink.finish();
        self.value_count_left -= count;
        Ok(())
    }

    /// `count` as a `u32`, when the stream has that many values left.
    fn take_count(&self, count: usize) -> Result<u32, DeltaError> {
        match u32::try_from(count) {
            Ok(count) if count <= self.value_count_left => Ok(count),
            Ok(_) | Err(_) => {
                let read_before = self.value_count - self.value_count_left;
                Err(DeltaError::ValueCount {
                    value_count: self.value_count,
                    read: u64::from(read_before) + count as u64,
                })
            }
        }
    }

    /// Moves to the next miniblock, reading the next block's header after the last one of
    /// a block, and checks its bit width.
    fn next_miniblock<T: DeltaInt>(&mut self, input: &[u8]) -> Result<(), DeltaError> {
        let next_index = self.miniblock_index.saturating_add(1);
        if next_index < self.miniblock_count {
            self.miniblock_index = next_index;
        } else {
            let mut position = self.position as usize;
            let (min_delta, widths_end) = self.read_block_header::<T>(input, &mut position)?;
            // Both are at most the input's length, a `u32` (`Self::new`).
            self.bit_widths_position = u32::try_from(position).unwrap_or(u32::MAX);
            self.position = u32::try_from(widths_end).unwrap_or(u32::MAX);
            self.miniblock_index = 0;
            self.min_delta = min_delta.to_bits();
        }
        let width_at = self.bit_widths_position as usize + self.miniblock_index as usize;
        let bit_width = *input.get(width_at).ok_or(DeltaError::UnexpectedEof)?;
        check_bit_width::<T>(bit_width)?;
        self.bit_width = bit_width;
        self.miniblock_value_count_left = self.miniblock_value_count;
        Ok(())
    }

    /// Hands the next `count` (`1..=miniblock_value_count_left`) deltas of the current
    /// miniblock to `sink`, and moves past them.
    ///
    /// A partly read group is unpacked alone, then whole groups a run at a time, then the
    /// group the walk ends inside. The last miniblock may be cut short at the end of
    /// `input`, as long as the bits of every value asked for are there.
    fn walk_miniblock<T: DeltaInt, S: DeltaSink<T>>(
        &mut self,
        input: &[u8],
        count: usize,
        sink: &mut S,
        deltas: &mut [T; UNPACK_VALUE_COUNT],
    ) -> Result<(), DeltaError> {
        debug_assert!(count > 0);
        debug_assert!(count <= self.miniblock_value_count_left as usize);
        let min_delta = T::from_bits(self.min_delta);
        let mut last = T::from_bits(self.last_value);
        let bit_width = usize::from(self.bit_width);
        if bit_width == 0 {
            last = sink.constant(count, min_delta, last);
        } else {
            let mut position = self.position as usize;
            let consumed = (self.miniblock_value_count - self.miniblock_value_count_left) as usize;
            let mut offset = consumed % GROUP_VALUE_COUNT;
            let mut left = count;
            // Each pass takes at least one value.
            while left > 0 {
                let group_count = if offset == 0 {
                    whole_groups_stored(input.len(), position, bit_width, left)
                } else {
                    0
                };
                if group_count > 0 {
                    let total_size = group_count * bit_width;
                    // Pass `&input[position..]` (at least `total_size` bytes) so SIMD
                    // kernels have a full 16-byte load window even on narrow 4-group
                    // miniblocks (`bit_width <= 3`).
                    if let Some(next_last) = sink.packed_groups(
                        &input[position..],
                        group_count,
                        self.bit_width,
                        min_delta,
                        last,
                    ) {
                        last = next_last;
                        position += total_size;
                    } else if self.bit_width == T::BIT_WIDTH_MAX {
                        let groups = T::as_byte_groups(&input[position..position + total_size]);
                        last = sink.full_width_groups(groups, min_delta, last);
                        position += total_size;
                    } else {
                        // Whole groups whose bytes are all in `input`, unpacked a run at a
                        // time.
                        let mut groups_left = group_count;
                        // Each pass unpacks at least one group.
                        while groups_left > 0 {
                            let run_groups =
                                groups_left.min(UNPACK_VALUE_COUNT / GROUP_VALUE_COUNT);
                            let run_size = run_groups * bit_width;
                            let run_deltas = &mut deltas[..run_groups * GROUP_VALUE_COUNT];
                            T::unpack(
                                &input[position..position + run_size],
                                run_deltas,
                                self.bit_width,
                            );
                            last = sink.deltas(run_deltas, min_delta, last);
                            position += run_size;
                            groups_left -= run_groups;
                        }
                    }
                    left -= group_count * GROUP_VALUE_COUNT;
                    continue;
                }
                // A group read from `offset`, the group the walk ends inside, or a group
                // cut short at the end of `input`, unpacked alone.
                let take = left.min(GROUP_VALUE_COUNT - offset);
                let group = unpack_group::<T>(input, position, self.bit_width, offset + take)?;
                last = sink.deltas(&group[offset..offset + take], min_delta, last);
                if offset + take == GROUP_VALUE_COUNT {
                    position += bit_width;
                }
                left -= take;
                offset = 0;
            }
            // At most the input's length, a `u32` (`Self::new`).
            self.position = u32::try_from(position)
                .ok()
                .ok_or(DeltaError::HeaderOverflow)?;
        }
        let count_u32 = u32::try_from(count)
            .ok()
            .ok_or(DeltaError::HeaderOverflow)?;
        debug_assert!(count_u32 <= self.miniblock_value_count_left);
        self.miniblock_value_count_left -= count_u32;
        self.last_value = last.to_bits();
        Ok(())
    }
}

/// What a walk over a miniblock does with its deltas: write the values they add up to,
/// sum them to skip, or evaluate a predicate directly into a selection bitmap.
trait DeltaSink<T: DeltaInt> {
    /// Handles the header's first value, which has no delta.
    fn first_value(&mut self, value: T);
    /// Takes the next `deltas` (each less the min delta), and returns the last value
    /// after them.
    fn deltas(&mut self, deltas: &[T], min_delta: T, last: T) -> T;
    /// Unpacks and consumes `group_count` whole 8-value groups directly from `packed`
    /// (`packed.len() >= group_count * usize::from(bit_width)`), returning `Some(last)`
    /// when handled in a fused pass or `None` to fall back to staged unpacking.
    #[inline]
    fn packed_groups(
        &mut self,
        _packed: &[u8],
        _group_count: usize,
        _bit_width: u8,
        _min_delta: T,
        _last: T,
    ) -> Option<T> {
        None
    }
    /// Takes whole 8-value groups of full-width little-endian raw deltas directly from
    /// the input slice, and returns the last value after them.
    fn full_width_groups(
        &mut self,
        groups: &[[T::Bytes; GROUP_VALUE_COUNT]],
        min_delta: T,
        last: T,
    ) -> T;
    /// Takes the next `count` deltas of a miniblock of bit width 0, each the min delta,
    /// and returns the last value after them.
    fn constant(&mut self, count: usize, min_delta: T, last: T) -> T;
    /// Flushes any buffered sink state at the end of a successful walk.
    #[inline]
    fn finish(&mut self) {}
}

/// Encodes a decoded `DeltaInt` into an output little-endian slot (`[u8; W]`).
trait DeltaSlot<T: DeltaInt>: Copy {
    fn encode(value: T) -> Self;

    /// Fused bit-unpack + `min_delta` + inclusive prefix-sum directly into `dst` (a
    /// multiple of 8 slots), returning `Some(last)` when this slot matches `T`'s native
    /// little-endian width.
    #[inline]
    fn unpack_delta_groups(
        _packed: &[u8],
        _dst: &mut [Self],
        _bit_width: u8,
        _min_delta: T,
        _last: T,
    ) -> Option<T> {
        None
    }

    /// Constant-stride (`bit_width == 0`) SIMD prefix sum over whole 8-value groups,
    /// returning `Some(last)` when supported natively.
    #[inline]
    fn fill_constant_groups(_dst: &mut [Self], _min_delta: T, _last: T) -> Option<T> {
        None
    }
}

impl DeltaSlot<u32> for [u8; 4] {
    #[inline]
    fn encode(value: u32) -> Self {
        value.to_le_bytes()
    }

    #[inline]
    fn unpack_delta_groups(
        packed: &[u8],
        dst: &mut [Self],
        bit_width: u8,
        min_delta: u32,
        last: u32,
    ) -> Option<u32> {
        if bit_width == 32 {
            return None;
        }
        Some(unpack_delta_u32_groups(
            packed,
            dst.as_flattened_mut(),
            bit_width,
            min_delta,
            last,
        ))
    }

    #[inline]
    fn fill_constant_groups(dst: &mut [Self], min_delta: u32, last: u32) -> Option<u32> {
        Some(fill_delta_const_u32(
            dst.as_flattened_mut(),
            min_delta,
            last,
        ))
    }
}

impl DeltaSlot<u64> for [u8; 8] {
    #[inline]
    fn encode(value: u64) -> Self {
        value.to_le_bytes()
    }

    #[inline]
    fn unpack_delta_groups(
        packed: &[u8],
        dst: &mut [Self],
        bit_width: u8,
        min_delta: u64,
        last: u64,
    ) -> Option<u64> {
        if bit_width == 64 {
            return None;
        }
        Some(unpack_delta_u64_groups(
            packed,
            dst.as_flattened_mut(),
            bit_width,
            min_delta,
            last,
        ))
    }

    #[inline]
    fn fill_constant_groups(dst: &mut [Self], min_delta: u64, last: u64) -> Option<u64> {
        Some(fill_delta_const_u64(
            dst.as_flattened_mut(),
            min_delta,
            last,
        ))
    }
}

// ---------------------------------------------------------------------------------------
// Layer 2 SIMD delta prefix-sum sinks over Layer 1 `drive_packed_u32` / `drive_packed_u64`

/// Broadcasts lane 3 of `v` across all 4 lanes purely in SIMD registers.
#[inline(always)]
fn broadcast_lane3_u32x4<S: Simd>(v: u32x4<S>) -> u32x4<S> {
    let hi = v.zip_high(v);
    hi.zip_high(hi)
}

#[inline(always)]
fn local_prefix_sum_u32x4<S: Simd>(
    simd: S,
    deltas: u32x4<S>,
    min_v: u32x4<S>,
    zero: u32x4<S>,
) -> u32x4<S> {
    let v = deltas + min_v;
    let v = v + simd.slide_u32x4::<3>(zero, v);
    v + simd.slide_u32x4::<2>(zero, v)
}

#[inline(always)]
fn local_prefix_sum_u64x2<S: Simd>(
    simd: S,
    deltas: u64x2<S>,
    min_v: u64x2<S>,
    zero: u64x2<S>,
) -> u64x2<S> {
    let v = deltas + min_v;
    v + simd.slide_u64x2::<1>(zero, v)
}

struct DeltaU32Factory {
    min_delta: u32,
    prev: u32,
}

struct DeltaU32Sink<S: Simd> {
    min_v: u32x4<S>,
    zero: u32x4<S>,
    carry: u32x4<S>,
}

impl<S: Simd> PackedU32Sink<S> for DeltaU32Sink<S> {
    type Group = [u8; 32];
    type State = u32;

    #[inline(always)]
    fn emit_u32x4_pair(&mut self, simd: S, dst: &mut [u8; 32], lo: u32x4<S>, hi: u32x4<S>) {
        let p_lo = local_prefix_sum_u32x4(simd, lo, self.min_v, self.zero);
        let p_hi = local_prefix_sum_u32x4(simd, hi, self.min_v, self.zero);
        let lo_sum = broadcast_lane3_u32x4(p_lo);
        let hi_sum = broadcast_lane3_u32x4(p_hi);
        let group_sum = lo_sum + hi_sum;
        let out_lo = p_lo + self.carry;
        let out_hi = p_hi + (self.carry + lo_sum);
        self.carry += group_sum;
        out_lo.bitcast::<u8x16<S>>().store_slice(&mut dst[0..16]);
        out_hi.bitcast::<u8x16<S>>().store_slice(&mut dst[16..32]);
    }

    #[inline(always)]
    fn finish_simd(self, _simd: S) -> u32 {
        self.carry[0]
    }
}

impl PackedU32SinkFactory for DeltaU32Factory {
    const MAX_BIT_WIDTH: u8 = 31;
    type Group = [u8; 32];
    type State = u32;
    type Sink<S: Simd> = DeltaU32Sink<S>;
    type Output = u32;

    #[inline(always)]
    fn create<S: Simd>(&self, simd: S) -> Self::Sink<S> {
        DeltaU32Sink {
            min_v: u32x4::splat(simd, self.min_delta),
            zero: u32x4::splat(simd, 0),
            carry: u32x4::splat(simd, self.prev),
        }
    }

    #[inline(always)]
    fn apply_simd(&mut self, state: u32) {
        self.prev = state;
    }

    #[inline(always)]
    fn emit_scalar_group(&mut self, dst: &mut [u8; 32], values: [u32; 8]) {
        let mut lanes = [[0_u8; 4]; 8];
        self.prev = write_delta_group(values, self.min_delta, self.prev, &mut lanes);
        dst.copy_from_slice(lanes.as_flattened());
    }

    #[inline(always)]
    fn finish(self) -> u32 {
        self.prev
    }
}

fn unpack_delta_u32_groups(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    min_delta: u32,
    prev: u32,
) -> u32 {
    assert!(dst.len().is_multiple_of(32));
    let (dst_groups, _) = dst.as_chunks_mut::<32>();
    drive_packed_u32(
        src,
        dst_groups,
        bit_width,
        DeltaU32Factory { min_delta, prev },
    )
}

#[inline(never)]
fn fill_delta_const_u32(dst: &mut [u8], min_delta: u32, prev: u32) -> u32 {
    assert!(dst.len().is_multiple_of(32));
    let (dst_groups, _) = dst.as_chunks_mut::<32>();
    if dst_groups.is_empty() {
        return prev;
    }
    if cfg!(target_endian = "little") {
        #[inline(always)]
        fn run<S: Simd>(simd: S, dst_groups: &mut [[u8; 32]], min_delta: u32, prev: u32) {
            let step4 = u32x4::splat(simd, min_delta.wrapping_mul(4));
            let step8 = u32x4::splat(simd, min_delta.wrapping_mul(8));
            let mut v0 = u32x4::load_array_ref(
                simd,
                &[
                    prev.wrapping_add(min_delta),
                    prev.wrapping_add(min_delta.wrapping_mul(2)),
                    prev.wrapping_add(min_delta.wrapping_mul(3)),
                    prev.wrapping_add(min_delta.wrapping_mul(4)),
                ],
            );
            let mut v1 = v0 + step4;
            for dst_group in dst_groups {
                v0.bitcast::<u8x16<S>>().store_slice(&mut dst_group[0..16]);
                v1.bitcast::<u8x16<S>>().store_slice(&mut dst_group[16..32]);
                v0 += step8;
                v1 += step8;
            }
        }
        let level = Level::new();
        dispatch!(level, simd => run(simd, dst_groups, min_delta, prev));
        return prev
            .wrapping_add(min_delta.wrapping_mul((dst_groups.len() as u32).wrapping_mul(8)));
    }
    let mut acc = prev;
    let (lanes, _) = dst.as_chunks_mut::<4>();
    for slot in lanes {
        acc = acc.wrapping_add(min_delta);
        *slot = acc.to_le_bytes();
    }
    acc
}

struct DeltaU64Factory {
    min_delta: u64,
    prev: u64,
}

struct DeltaU64Sink<S: Simd> {
    min_v: u64x2<S>,
    zero: u64x2<S>,
    carry: u64x2<S>,
}

impl<S: Simd> PackedU64Sink<S> for DeltaU64Sink<S> {
    type Group = [u8; 64];
    type State = u64;

    #[inline(always)]
    fn emit_u64x2_quad(
        &mut self,
        simd: S,
        dst: &mut [u8; 64],
        p0: u64x2<S>,
        p1: u64x2<S>,
        p2: u64x2<S>,
        p3: u64x2<S>,
    ) {
        let s0 = local_prefix_sum_u64x2(simd, p0, self.min_v, self.zero);
        let s1 = local_prefix_sum_u64x2(simd, p1, self.min_v, self.zero);
        let s2 = local_prefix_sum_u64x2(simd, p2, self.min_v, self.zero);
        let s3 = local_prefix_sum_u64x2(simd, p3, self.min_v, self.zero);
        let t1 = s1 + s0.zip_high(s0);
        let t3 = s3 + s2.zip_high(s2);
        let lo_sum = t1.zip_high(t1);
        let hi_sum = t3.zip_high(t3);
        let group_sum = lo_sum + hi_sum;
        let carry_hi = self.carry + lo_sum;
        let out0 = s0 + self.carry;
        let out1 = t1 + self.carry;
        let out2 = s2 + carry_hi;
        let out3 = t3 + carry_hi;
        self.carry += group_sum;
        out0.bitcast::<u8x16<S>>().store_slice(&mut dst[0..16]);
        out1.bitcast::<u8x16<S>>().store_slice(&mut dst[16..32]);
        out2.bitcast::<u8x16<S>>().store_slice(&mut dst[32..48]);
        out3.bitcast::<u8x16<S>>().store_slice(&mut dst[48..64]);
    }

    #[inline(always)]
    fn finish_simd(self, _simd: S) -> u64 {
        self.carry[0]
    }
}

impl PackedU64SinkFactory for DeltaU64Factory {
    const MAX_BIT_WIDTH: u8 = 57;
    type Group = [u8; 64];
    type State = u64;
    type Sink<S: Simd> = DeltaU64Sink<S>;
    type Output = u64;

    #[inline(always)]
    fn create<S: Simd>(&self, simd: S) -> Self::Sink<S> {
        DeltaU64Sink {
            min_v: u64x2::splat(simd, self.min_delta),
            zero: u64x2::splat(simd, 0),
            carry: u64x2::splat(simd, self.prev),
        }
    }

    #[inline(always)]
    fn apply_simd(&mut self, state: u64) {
        self.prev = state;
    }

    #[inline(always)]
    fn emit_scalar_group(&mut self, dst: &mut [u8; 64], values: [u64; 8]) {
        let mut lanes = [[0_u8; 8]; 8];
        self.prev = write_delta_group(values, self.min_delta, self.prev, &mut lanes);
        dst.copy_from_slice(lanes.as_flattened());
    }

    #[inline(always)]
    fn finish(self) -> u64 {
        self.prev
    }
}

fn unpack_delta_u64_groups(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    min_delta: u64,
    prev: u64,
) -> u64 {
    assert!(dst.len().is_multiple_of(64));
    let (dst_groups, _) = dst.as_chunks_mut::<64>();
    drive_packed_u64(
        src,
        dst_groups,
        bit_width,
        DeltaU64Factory { min_delta, prev },
    )
}

#[inline(never)]
fn fill_delta_const_u64(dst: &mut [u8], min_delta: u64, prev: u64) -> u64 {
    assert!(dst.len().is_multiple_of(64));
    let (dst_groups, _) = dst.as_chunks_mut::<64>();
    if dst_groups.is_empty() {
        return prev;
    }
    if cfg!(target_endian = "little") {
        #[inline(always)]
        fn run<S: Simd>(simd: S, dst_groups: &mut [[u8; 64]], min_delta: u64, prev: u64) {
            let step2 = u64x2::splat(simd, min_delta.wrapping_mul(2));
            let step8 = u64x2::splat(simd, min_delta.wrapping_mul(8));
            let mut v0 = u64x2::load_array_ref(
                simd,
                &[
                    prev.wrapping_add(min_delta),
                    prev.wrapping_add(min_delta.wrapping_mul(2)),
                ],
            );
            let mut v1 = v0 + step2;
            let mut v2 = v1 + step2;
            let mut v3 = v2 + step2;
            for dst_group in dst_groups {
                v0.bitcast::<u8x16<S>>().store_slice(&mut dst_group[0..16]);
                v1.bitcast::<u8x16<S>>().store_slice(&mut dst_group[16..32]);
                v2.bitcast::<u8x16<S>>().store_slice(&mut dst_group[32..48]);
                v3.bitcast::<u8x16<S>>().store_slice(&mut dst_group[48..64]);
                v0 += step8;
                v1 += step8;
                v2 += step8;
                v3 += step8;
            }
        }
        let level = Level::new();
        dispatch!(level, simd => run(simd, dst_groups, min_delta, prev));
        return prev
            .wrapping_add(min_delta.wrapping_mul((dst_groups.len() as u64).wrapping_mul(8)));
    }
    let mut acc = prev;
    let (lanes, _) = dst.as_chunks_mut::<8>();
    for slot in lanes {
        acc = acc.wrapping_add(min_delta);
        *slot = acc.to_le_bytes();
    }
    acc
}

impl DeltaSlot<u32> for [u8; 1] {
    #[inline]
    fn encode(value: u32) -> Self {
        [value.to_le_bytes()[0]]
    }
}

impl DeltaSlot<u32> for [u8; 2] {
    #[inline]
    fn encode(value: u32) -> Self {
        let le = value.to_le_bytes();
        [le[0], le[1]]
    }
}

/// Writes the values the deltas add up to into `dst`, front to back (both full-width
/// 4/8-byte slots and narrowed 1/2-byte `INT_8`/`INT_16` slots).
struct WriteValues<'a, S> {
    dst: &'a mut [S],
}

impl<S> WriteValues<'_, S> {
    /// The next `count` values of `dst`, which are taken off it.
    #[inline]
    fn next(&mut self, count: usize) -> &mut [S] {
        let (head, tail) = std::mem::take(&mut self.dst).split_at_mut(count);
        self.dst = tail;
        head
    }
}

impl<T: DeltaInt, S: DeltaSlot<T>> DeltaSink<T> for WriteValues<'_, S> {
    #[inline]
    fn first_value(&mut self, value: T) {
        self.next(1)[0] = S::encode(value);
    }

    #[inline]
    fn deltas(&mut self, deltas: &[T], min_delta: T, last: T) -> T {
        let dst = self.next(deltas.len());
        let (groups, deltas_rest) = deltas.as_chunks::<GROUP_VALUE_COUNT>();
        let (value_groups, values_rest) = dst.as_chunks_mut::<GROUP_VALUE_COUNT>();
        let mut last = last;
        // A group's sums are taken apart from `last`, so the chain from one value to the
        // next is one add a group rather than one a value, and groups overlap.
        for (&group, values) in groups.iter().zip(value_groups) {
            last = write_delta_group(group, min_delta, last, values);
        }
        for (delta, value) in deltas_rest.iter().zip(values_rest) {
            last = last.wrapping_add(min_delta.wrapping_add(*delta));
            *value = S::encode(last);
        }
        last
    }

    #[inline]
    fn packed_groups(
        &mut self,
        packed: &[u8],
        group_count: usize,
        bit_width: u8,
        min_delta: T,
        last: T,
    ) -> Option<T> {
        let value_count = group_count * GROUP_VALUE_COUNT;
        let next = S::unpack_delta_groups(
            packed,
            &mut self.dst[..value_count],
            bit_width,
            min_delta,
            last,
        )?;
        let _ = self.next(value_count);
        Some(next)
    }

    #[inline]
    fn full_width_groups(
        &mut self,
        groups: &[[T::Bytes; GROUP_VALUE_COUNT]],
        min_delta: T,
        last: T,
    ) -> T {
        let dst = self.next(groups.len() * GROUP_VALUE_COUNT);
        let (value_groups, values_rest) = dst.as_chunks_mut::<GROUP_VALUE_COUNT>();
        debug_assert!(values_rest.is_empty());
        let mut last = last;
        for (raw_group, values) in groups.iter().zip(value_groups) {
            let group = raw_group.map(T::from_le);
            last = write_delta_group(group, min_delta, last, values);
        }
        last
    }

    #[inline]
    fn constant(&mut self, count: usize, min_delta: T, last: T) -> T {
        let dst = self.next(count);
        if min_delta == T::default() {
            dst.fill(S::encode(last));
            return last;
        }
        let whole = count - (count % GROUP_VALUE_COUNT);
        let mut last = last;
        let tail = if whole > 0
            && let Some(next_last) = S::fill_constant_groups(&mut dst[..whole], min_delta, last)
        {
            last = next_last;
            &mut dst[whole..]
        } else {
            dst
        };
        for value in tail {
            last = last.wrapping_add(min_delta);
            *value = S::encode(last);
        }
        last
    }
}

/// Sums the deltas into the last value, writing nothing.
struct SumValues;

impl<T: DeltaInt> DeltaSink<T> for SumValues {
    #[inline]
    fn first_value(&mut self, _value: T) {}

    #[inline]
    fn deltas(&mut self, deltas: &[T], min_delta: T, last: T) -> T {
        let sum = deltas
            .iter()
            .fold(T::default(), |sum, delta| sum.wrapping_add(*delta));
        last.wrapping_add(sum)
            .wrapping_add(min_delta.wrapping_mul_count(deltas.len()))
    }

    #[inline]
    fn full_width_groups(
        &mut self,
        groups: &[[T::Bytes; GROUP_VALUE_COUNT]],
        min_delta: T,
        last: T,
    ) -> T {
        let mut sum = T::default();
        for raw_group in groups {
            for &bytes in raw_group {
                sum = sum.wrapping_add(T::from_le(bytes));
            }
        }
        last.wrapping_add(sum)
            .wrapping_add(min_delta.wrapping_mul_count(groups.len() * GROUP_VALUE_COUNT))
    }

    #[inline]
    fn constant(&mut self, count: usize, min_delta: T, last: T) -> T {
        last.wrapping_add(min_delta.wrapping_mul_count(count))
    }
}

/// Evaluates `[lo, hi]` against `op`, returning `Some(true)` if every value in `[lo, hi]`
/// matches, `Some(false)` if none match, or `None` if mixed.
#[inline]
fn eval_closed_range<V: Copy + Ord>(lo: V, hi: V, op: ScalarCompareOp<V>) -> Option<bool> {
    match op {
        ScalarCompareOp::Eq(t) => {
            if t < lo || t > hi {
                Some(false)
            } else if lo == hi {
                Some(true)
            } else {
                None
            }
        }
        ScalarCompareOp::NotEq(t) => {
            if t < lo || t > hi {
                Some(true)
            } else if lo == hi {
                Some(false)
            } else {
                None
            }
        }
        ScalarCompareOp::Lt(t) => {
            if hi < t {
                Some(true)
            } else if lo >= t {
                Some(false)
            } else {
                None
            }
        }
        ScalarCompareOp::LtEq(t) => {
            if hi <= t {
                Some(true)
            } else if lo > t {
                Some(false)
            } else {
                None
            }
        }
        ScalarCompareOp::Gt(t) => {
            if lo > t {
                Some(true)
            } else if hi <= t {
                Some(false)
            } else {
                None
            }
        }
        ScalarCompareOp::GtEq(t) => {
            if lo >= t {
                Some(true)
            } else if hi < t {
                Some(false)
            } else {
                None
            }
        }
        ScalarCompareOp::Between { low, high } => {
            if hi < low || lo > high {
                Some(false)
            } else if lo >= low && hi <= high {
                Some(true)
            } else {
                None
            }
        }
    }
}

/// Evaluates an 8-element integer group against `op` into an LSB-first `u8` bitmask.
#[inline(always)]
fn eval_ord_octet<V: Copy + Ord>(vals: [V; GROUP_VALUE_COUNT], op: ScalarCompareOp<V>) -> u8 {
    macro_rules! pack {
        ($pred:expr) => {{
            let f = $pred;
            u8::from(f(vals[0]))
                | (u8::from(f(vals[1])) << 1)
                | (u8::from(f(vals[2])) << 2)
                | (u8::from(f(vals[3])) << 3)
                | (u8::from(f(vals[4])) << 4)
                | (u8::from(f(vals[5])) << 5)
                | (u8::from(f(vals[6])) << 6)
                | (u8::from(f(vals[7])) << 7)
        }};
    }
    match op {
        ScalarCompareOp::Eq(t) => pack!(|v| v == t),
        ScalarCompareOp::NotEq(t) => pack!(|v| v != t),
        ScalarCompareOp::Lt(t) => pack!(|v| v < t),
        ScalarCompareOp::LtEq(t) => pack!(|v| v <= t),
        ScalarCompareOp::Gt(t) => pack!(|v| v > t),
        ScalarCompareOp::GtEq(t) => pack!(|v| v >= t),
        ScalarCompareOp::Between { low, high } => pack!(|v| v >= low && v <= high),
    }
}

/// Typed integer lane for `DELTA_BINARY_PACKED` predicate evaluation (`i32`, `u32`, `i64`,
/// `u64`), paired with its wire `DeltaInt` bit representation (`u32` or `u64`).
trait DeltaEvalInt: Copy + Ord + Into<i128> + TryFrom<i128> {
    type Wire: DeltaInt;

    fn from_wire(bits: Self::Wire) -> Self;

    /// Returns `Some((min, max))` for the arithmetic progression
    /// `last + 1*min_delta ..= last + count*min_delta` (`count >= 1`) when no wrap occurs.
    #[inline]
    fn progression_bounds(
        last: Self::Wire,
        min_delta: Self::Wire,
        count: usize,
    ) -> Option<(Self, Self)> {
        let base: i128 = Self::from_wire(last).into();
        let step = min_delta.to_signed_i128();
        let count_i = i128::try_from(count).ok()?;
        let first = Self::try_from(base + step).ok()?;
        let end = Self::try_from(base + step.checked_mul(count_i)?).ok()?;
        Some((first.min(end), first.max(end)))
    }
}

impl DeltaEvalInt for i32 {
    type Wire = u32;

    #[inline]
    fn from_wire(bits: u32) -> Self {
        bits.cast_signed()
    }
}

impl DeltaEvalInt for u32 {
    type Wire = Self;

    #[inline]
    fn from_wire(bits: Self) -> Self {
        bits
    }
}

impl DeltaEvalInt for i64 {
    type Wire = u64;

    #[inline]
    fn from_wire(bits: u64) -> Self {
        bits.cast_signed()
    }
}

impl DeltaEvalInt for u64 {
    type Wire = Self;

    #[inline]
    fn from_wire(bits: Self) -> Self {
        bits
    }
}

/// Evaluates `op` directly over `DELTA_BINARY_PACKED` miniblocks into a caller-owned
/// `BitsMut` selection mask without staging decoded integers.
///
/// Buffers up to 64 match bits in `(pending, pending_bits)` so that after aligning past
/// `first_value` (1 bit) to a byte boundary once, every subsequent 8-value group ANDs
/// directly into `sel_bytes` without unaligned bit-shifting.
struct EvalSink<'a, V: DeltaEvalInt> {
    op: ScalarCompareOp<V>,
    sel_bytes: &'a mut [u8],
    sel_bit_offset: usize,
    /// Bits already flushed into `sel_bytes`.
    flushed: u32,
    /// Unflushed LSB-first match bits (`0..=64`) starting at `sel_bit_offset + flushed`.
    pending: u64,
    pending_bits: u32,
}

impl<'a, V: DeltaEvalInt> EvalSink<'a, V> {
    #[inline]
    fn new(op: ScalarCompareOp<V>, selection: BitsMut<'a>) -> Self {
        let BitsMut { bytes, bit_offset } = selection;
        debug_assert!(u32::try_from(bit_offset).is_ok());
        Self {
            op,
            sel_bytes: bytes,
            sel_bit_offset: bit_offset,
            flushed: 0,
            pending: 0,
            pending_bits: 0,
        }
    }

    #[inline]
    fn any_selected(&self, count: u32) -> bool {
        let start = self.sel_bit_offset as u32 + self.flushed + self.pending_bits;
        any_bit_set(self.sel_bytes, start, count)
    }

    /// Pushes `bit_count` (`1..=8`) LSB-first match bits into `pending`, flushing whole
    /// bytes once `pending` cannot fit another 8-bit push (`pending_bits > 56`).
    #[inline(always)]
    fn push_bits(&mut self, bits: u8, bit_count: u32) {
        debug_assert!(bit_count > 0 && bit_count <= 8);
        debug_assert!(bit_count == 8 || (bits >> bit_count) == 0);
        debug_assert!(self.pending_bits <= 56);
        self.pending |= u64::from(bits) << self.pending_bits;
        self.pending_bits += bit_count;
        if self.pending_bits > 56 {
            self.flush_aligned();
        }
    }

    /// Aligns to a byte boundary once, then ANDs all complete bytes in `pending` directly
    /// into `sel_bytes`, using a 64-bit word AND when a full 8-byte word is ready.
    #[inline(never)]
    fn flush_aligned(&mut self) {
        if self.pending_bits == 0 {
            return;
        }
        let bit_pos = self.sel_bit_offset + self.flushed as usize;
        let rem_align = bit_pos & 7;
        if rem_align != 0 {
            let align = (8 - rem_align).min(self.pending_bits as usize) as u32;
            and_bits_word(self.sel_bytes, bit_pos, self.pending, align);
            self.pending >>= align;
            self.pending_bits -= align;
            self.flushed += align;
        }
        let full_bytes = (self.pending_bits >> 3) as usize;
        if full_bytes == 8 {
            let byte_pos = (self.sel_bit_offset + self.flushed as usize) >> 3;
            let dst = &mut self.sel_bytes[byte_pos..byte_pos + 8];
            let word = u64::from_le_bytes([
                dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[6], dst[7],
            ]);
            dst.copy_from_slice(&(word & self.pending).to_le_bytes());
            self.pending = 0;
            self.pending_bits = 0;
            self.flushed += 64;
        } else if full_bytes > 0 {
            let byte_pos = (self.sel_bit_offset + self.flushed as usize) >> 3;
            let mask_bytes = self.pending.to_le_bytes();
            for (dst, &mask) in self.sel_bytes[byte_pos..byte_pos + full_bytes]
                .iter_mut()
                .zip(&mask_bytes[..full_bytes])
            {
                *dst &= mask;
            }
            let bits_flushed = (full_bytes * 8) as u32;
            debug_assert!(bits_flushed < 64);
            self.pending >>= bits_flushed;
            self.pending_bits -= bits_flushed;
            self.flushed += bits_flushed;
        }
    }

    /// Flushes every pending bit into `sel_bytes`.
    #[inline]
    fn flush(&mut self) {
        self.flush_aligned();
        if self.pending_bits > 0 {
            and_bits_word(
                self.sel_bytes,
                self.sel_bit_offset + self.flushed as usize,
                self.pending,
                self.pending_bits,
            );
            self.flushed += self.pending_bits;
            self.pending = 0;
            self.pending_bits = 0;
        }
    }

    #[inline]
    fn skip_selection(&mut self, count: u32) {
        self.flush();
        self.flushed += count;
    }

    #[inline]
    fn clear_selection(&mut self, count: u32) {
        self.flush();
        fill_bits_preserving(
            BitsMut {
                bytes: self.sel_bytes,
                bit_offset: self.sel_bit_offset + self.flushed as usize,
            },
            count,
            false,
        );
        self.flushed += count;
    }
}

impl<V: DeltaEvalInt> DeltaSink<V::Wire> for EvalSink<'_, V> {
    #[inline]
    fn first_value(&mut self, value: V::Wire) {
        self.push_bits(u8::from(self.op.eval(V::from_wire(value))), 1);
    }

    #[inline(never)]
    fn deltas(&mut self, deltas: &[V::Wire], min_delta: V::Wire, last: V::Wire) -> V::Wire {
        let count_u32 = u32::try_from(deltas.len()).unwrap_or(u32::MAX);
        if !self.any_selected(count_u32) {
            self.skip_selection(count_u32);
            return SumValues.deltas(deltas, min_delta, last);
        }
        let op = self.op;
        let (groups, rest) = deltas.as_chunks::<GROUP_VALUE_COUNT>();
        let mut last = last;
        for &group in groups {
            let partials = delta_group_partials(group, min_delta);
            let vals = partials.map(|p| V::from_wire(last.wrapping_add(p)));
            self.push_bits(eval_ord_octet(vals, op), 8);
            last = last.wrapping_add(partials[7]);
        }
        if !rest.is_empty() {
            let mut tail_byte = 0_u8;
            for (bit, &delta) in rest.iter().enumerate() {
                last = last.wrapping_add(min_delta.wrapping_add(delta));
                tail_byte |= u8::from(op.eval(V::from_wire(last))) << bit;
            }
            self.push_bits(tail_byte, rest.len() as u32);
        }
        last
    }

    #[inline(never)]
    fn full_width_groups(
        &mut self,
        groups: &[[<V::Wire as DeltaInt>::Bytes; GROUP_VALUE_COUNT]],
        min_delta: V::Wire,
        last: V::Wire,
    ) -> V::Wire {
        let op = self.op;
        let mut last = last;
        for chunk in groups.chunks(UNPACK_VALUE_COUNT / GROUP_VALUE_COUNT) {
            let chunk_vals = u32::try_from(chunk.len() * GROUP_VALUE_COUNT).unwrap_or(u32::MAX);
            if !self.any_selected(chunk_vals) {
                self.skip_selection(chunk_vals);
                last = SumValues.full_width_groups(chunk, min_delta, last);
                continue;
            }
            for raw_group in chunk {
                let group = raw_group.map(V::Wire::from_le);
                let partials = delta_group_partials(group, min_delta);
                let vals = partials.map(|p| V::from_wire(last.wrapping_add(p)));
                self.push_bits(eval_ord_octet(vals, op), 8);
                last = last.wrapping_add(partials[7]);
            }
        }
        last
    }

    #[inline(never)]
    fn constant(&mut self, count: usize, min_delta: V::Wire, last: V::Wire) -> V::Wire {
        let count_u32 = u32::try_from(count).unwrap_or(u32::MAX);
        let end_last = last.wrapping_add(min_delta.wrapping_mul_count(count));
        if count == 0 || !self.any_selected(count_u32) {
            self.skip_selection(count_u32);
            return end_last;
        }
        let op = self.op;
        // O(1) constant run or monotonic arithmetic-progression miniblock pruning.
        if let Some((lo, hi)) = V::progression_bounds(last, min_delta, count) {
            match eval_closed_range(lo, hi, op) {
                Some(true) => {
                    self.skip_selection(count_u32);
                    return end_last;
                }
                Some(false) => {
                    self.clear_selection(count_u32);
                    return end_last;
                }
                None => {}
            }
        }
        let mut cur = last;
        let mut left = count;
        while left > 0 {
            let take = left.min(UNPACK_VALUE_COUNT);
            let take_u32 = take as u32;
            if !self.any_selected(take_u32) {
                self.skip_selection(take_u32);
                cur = cur.wrapping_add(min_delta.wrapping_mul_count(take));
                left -= take;
                continue;
            }
            let mut idx = 0_usize;
            while idx < take {
                let octet = (take - idx).min(8);
                let mut byte = 0_u8;
                for bit in 0..octet {
                    cur = cur.wrapping_add(min_delta);
                    byte |= u8::from(op.eval(V::from_wire(cur))) << bit;
                }
                self.push_bits(byte, octet as u32);
                idx += octet;
            }
            left -= take;
        }
        debug_assert!(V::from_wire(cur) == V::from_wire(end_last));
        end_last
    }

    #[inline]
    fn finish(&mut self) {
        self.flush();
    }
}

/// Computes the depth-3 tree prefix sums of one 8-value group of `DELTA_BINARY_PACKED`
/// deltas (each adjusted by `min_delta`), independent of `last`.
#[inline]
fn delta_group_partials<T: DeltaInt>(
    group: [T; GROUP_VALUE_COUNT],
    min_delta: T,
) -> [T; GROUP_VALUE_COUNT] {
    let adjusted = group.map(|delta| delta.wrapping_add(min_delta));
    let sum_01 = adjusted[0].wrapping_add(adjusted[1]);
    let sum_23 = adjusted[2].wrapping_add(adjusted[3]);
    let sum_45 = adjusted[4].wrapping_add(adjusted[5]);
    let sum_67 = adjusted[6].wrapping_add(adjusted[7]);
    let sum_0123 = sum_01.wrapping_add(sum_23);
    let sum_4567 = sum_45.wrapping_add(sum_67);
    [
        adjusted[0],
        sum_01,
        sum_01.wrapping_add(adjusted[2]),
        sum_0123,
        sum_0123.wrapping_add(adjusted[4]),
        sum_0123.wrapping_add(sum_45),
        sum_0123.wrapping_add(sum_45.wrapping_add(adjusted[6])),
        sum_0123.wrapping_add(sum_4567),
    ]
}

/// Writes one 8-value group of `DELTA_BINARY_PACKED` values using an explicit depth-3
/// tree prefix sum so the loop-carried dependency is one add per group rather than eight.
#[inline]
fn write_delta_group<T: DeltaInt, S: DeltaSlot<T>>(
    group: [T; GROUP_VALUE_COUNT],
    min_delta: T,
    last: T,
    values: &mut [S; GROUP_VALUE_COUNT],
) -> T {
    let partials = delta_group_partials(group, min_delta);
    for (value, partial) in values.iter_mut().zip(partials) {
        *value = S::encode(last.wrapping_add(partial));
    }
    last.wrapping_add(partials[7])
}

/// How many of the `value_count / 8` whole groups at `position` of an input of
/// `input_size` bytes, `bit_width` (`1..=64`) bytes each, it holds: all of them, but for
/// a last miniblock cut short.
fn whole_groups_stored(
    input_size: usize,
    position: usize,
    bit_width: usize,
    value_count: usize,
) -> usize {
    let group_count = value_count / GROUP_VALUE_COUNT;
    let size_left = input_size.saturating_sub(position);
    // Checked: a 32-bit `usize` overflows at a miniblock of 2^31 values, which is then
    // as short as one that does not fit.
    if group_count
        .checked_mul(bit_width)
        .is_some_and(|size| size <= size_left)
    {
        group_count
    } else {
        // Only a stream's last miniblock is short, so this division is rare.
        size_left.checked_div(bit_width).unwrap_or(0)
    }
}

/// Checks a miniblock's bit width against the widest its values allow.
fn check_bit_width<T: DeltaInt>(bit_width: u8) -> Result<(), DeltaError> {
    if bit_width > T::BIT_WIDTH_MAX {
        return Err(DeltaError::InvalidBitWidth {
            bit_width,
            bit_width_max: T::BIT_WIDTH_MAX,
        });
    }
    Ok(())
}

/// Unpacks the group at `position` of `input`, of which the first `value_count` (`1..=8`)
/// values are needed, padding it with zeros when `input` ends inside it after those
/// values' bits.
#[inline(never)]
fn unpack_group<T: DeltaInt>(
    input: &[u8],
    position: usize,
    bit_width: u8,
    value_count: usize,
) -> Result<[T; GROUP_VALUE_COUNT], DeltaError> {
    let width = usize::from(bit_width);
    let stored = input.get(position..).unwrap_or_default();
    if stored.len() < (value_count * width).div_ceil(8) {
        return Err(DeltaError::UnexpectedEof);
    }
    Ok(T::unpack_group_padded(stored, bit_width))
}

/// Reads a header count, a ULEB128 varint of at most 32 bits, at `*position` of `input`.
/// It is read as 64 bits so a padded count, as long as any 64-bit varint, is accepted.
fn read_header_count(input: &[u8], position: &mut usize) -> Result<u32, DeltaError> {
    u32::try_from(read_header_varint(input, position)?)
        .ok()
        .ok_or(DeltaError::HeaderOverflow)
}

/// Reads a zigzag-encoded ULEB128 varint at `*position` of `input`.
fn read_zigzag(input: &[u8], position: &mut usize) -> Result<i64, DeltaError> {
    Ok(read_header_varint(input, position)?.zigzag_decode())
}

/// Reads a ULEB128 varint of at most 64 bits at `*position` of `input`, and moves
/// `*position` past it.
///
/// Kept out of line: headers are read once a miniblock, and inlining the varint decoder
/// here grew `next_miniblock` past being inlined into the value loop (4% on
/// `int32_delta/read`).
#[inline(never)]
fn read_header_varint(input: &[u8], position: &mut usize) -> Result<u64, DeltaError> {
    match read_uleb128::<u64>(input, *position) {
        Ok((value, length)) => {
            *position += usize::from(length);
            Ok(value)
        }
        Err(VarintError::UnexpectedEof) => Err(DeltaError::UnexpectedEof),
        Err(VarintError::Overflow) => Err(DeltaError::HeaderOverflow),
    }
}

/// The values in each miniblock of a block of `block_size` values in `miniblock_count`
/// miniblocks, which the format requires to be a positive multiple of 32, in a block
/// that is a positive multiple of 128. arrow-rs and Arrow C++ hold a stream to the same,
/// and every known writer makes blocks of 128 values in 4 miniblocks.
fn miniblock_value_count(block_size: u32, miniblock_count: u32) -> Result<u32, DeltaError> {
    let error = DeltaError::InvalidBlockShape {
        block_size,
        miniblock_count,
    };
    let Some(miniblock_value_count) = block_size.checked_div(miniblock_count) else {
        return Err(error);
    };
    if block_size == 0 || !block_size.is_multiple_of(128) {
        return Err(error);
    }
    if !block_size.is_multiple_of(miniblock_count) {
        return Err(error);
    }
    if !miniblock_value_count.is_multiple_of(32) {
        return Err(error);
    }
    Ok(miniblock_value_count)
}

/// An unsigned integer the stream's values are summed in, wrapping as the signed values
/// of the same width do: `u32` for `INT32`, `u64` for `INT64`.
trait DeltaInt: Copy + Default + Eq {
    /// A value's little-endian bytes.
    type Bytes: Copy;
    /// The widest bit width a miniblock of these values may have.
    const BIT_WIDTH_MAX: u8;
    /// The value a header's first value or min delta gives, which must fit the type.
    fn from_header(value: i64) -> Result<Self, DeltaError>;
    /// The low bits of `bits`.
    fn from_bits(bits: u64) -> Self;
    /// The value, zero-extended.
    fn to_bits(self) -> u64;
    /// The two's-complement signed value widened to `i128`.
    fn to_signed_i128(self) -> i128;
    fn wrapping_add(self, other: Self) -> Self;
    /// The value times `count`, wrapping.
    fn wrapping_mul_count(self, count: usize) -> Self;
    fn from_le(bytes: Self::Bytes) -> Self;
    /// Reinterprets a slice of whole 8-value full-width groups as little-endian raw bytes.
    fn as_byte_groups(src: &[u8]) -> &[[Self::Bytes; GROUP_VALUE_COUNT]];
    /// Unpacks `dst.len()` (a multiple of 8) values of `bit_width` bits from `src`.
    fn unpack(src: &[u8], dst: &mut [Self], bit_width: u8);
    /// Unpacks one 8-value group of `bit_width` bits from `src`, zero-padding when `src`
    /// holds fewer than `bit_width` bytes.
    fn unpack_group_padded(src: &[u8], bit_width: u8) -> [Self; GROUP_VALUE_COUNT];
}

impl DeltaInt for u32 {
    type Bytes = [u8; 4];
    const BIT_WIDTH_MAX: u8 = 32;

    fn from_header(value: i64) -> Result<Self, DeltaError> {
        // arrow-rs turns a 32-bit stream's value outside the range away too.
        i32::try_from(value)
            .ok()
            .map(i32::cast_unsigned)
            .ok_or(DeltaError::ValueOverflow)
    }

    fn from_bits(bits: u64) -> Self {
        let bytes = bits.to_le_bytes();
        Self::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    fn to_bits(self) -> u64 {
        u64::from(self)
    }

    fn to_signed_i128(self) -> i128 {
        i128::from(self.cast_signed())
    }

    fn wrapping_add(self, other: Self) -> Self {
        self.wrapping_add(other)
    }

    fn wrapping_mul_count(self, count: usize) -> Self {
        // Only the count's low 32 bits matter to a product that wraps at 32.
        self.wrapping_mul(Self::from_bits(count as u64))
    }

    fn from_le(bytes: Self::Bytes) -> Self {
        Self::from_le_bytes(bytes)
    }

    fn as_byte_groups(src: &[u8]) -> &[[Self::Bytes; GROUP_VALUE_COUNT]] {
        let (values, rest) = src.as_chunks::<4>();
        debug_assert_eq!(rest.len(), 0);
        let (groups, tail) = values.as_chunks::<GROUP_VALUE_COUNT>();
        debug_assert_eq!(tail.len(), 0);
        groups
    }

    fn unpack(src: &[u8], dst: &mut [Self], bit_width: u8) {
        unpack_groups_u32(src, dst, bit_width);
    }

    fn unpack_group_padded(src: &[u8], bit_width: u8) -> [Self; GROUP_VALUE_COUNT] {
        unpack_group_padded(src, bit_width)
    }
}

impl DeltaInt for u64 {
    type Bytes = [u8; 8];
    const BIT_WIDTH_MAX: u8 = 64;

    fn from_header(value: i64) -> Result<Self, DeltaError> {
        Ok(value.cast_unsigned())
    }

    fn from_bits(bits: u64) -> Self {
        bits
    }

    fn to_bits(self) -> u64 {
        self
    }

    fn to_signed_i128(self) -> i128 {
        i128::from(self.cast_signed())
    }

    fn wrapping_add(self, other: Self) -> Self {
        self.wrapping_add(other)
    }

    fn wrapping_mul_count(self, count: usize) -> Self {
        self.wrapping_mul(count as Self)
    }

    fn from_le(bytes: Self::Bytes) -> Self {
        Self::from_le_bytes(bytes)
    }

    fn as_byte_groups(src: &[u8]) -> &[[Self::Bytes; GROUP_VALUE_COUNT]] {
        let (values, rest) = src.as_chunks::<8>();
        debug_assert_eq!(rest.len(), 0);
        let (groups, tail) = values.as_chunks::<GROUP_VALUE_COUNT>();
        debug_assert_eq!(tail.len(), 0);
        groups
    }

    fn unpack(src: &[u8], dst: &mut [Self], bit_width: u8) {
        unpack_groups_u64(src, dst, bit_width);
    }

    fn unpack_group_padded(src: &[u8], bit_width: u8) -> [Self; GROUP_VALUE_COUNT] {
        unpack_group_padded(src, bit_width)
    }
}

/// Default `DELTA_BINARY_PACKED` block size (128 values, 4 miniblocks of 32 values each).
const ENCODE_BLOCK_SIZE: usize = 128;
const ENCODE_MINIBLOCKS: usize = 4;
const ENCODE_MINIBLOCK_SIZE: usize = 32;

const _: () = assert!(ENCODE_MINIBLOCKS * ENCODE_MINIBLOCK_SIZE == ENCODE_BLOCK_SIZE);

/// Encodes `values` into a Parquet `DELTA_BINARY_PACKED` `INT32` stream appended to `out`.
pub(crate) fn encode_delta_binary_packed_i32(values: &[i32], out: &mut Vec<u8>) {
    write_uleb128_u32(out, ENCODE_BLOCK_SIZE as u32);
    write_uleb128_u32(out, ENCODE_MINIBLOCKS as u32);
    debug_assert!(u32::try_from(values.len()).is_ok());
    write_uleb128_u32(out, values.len() as u32);
    let Some((&first, rest)) = values.split_first() else {
        write_zigzag_i32(out, 0);
        return;
    };
    write_zigzag_i32(out, first);
    if rest.is_empty() {
        return;
    }

    let mut prev = first;
    let mut deltas = [0_i32; ENCODE_BLOCK_SIZE];
    let mut rel = [0_u32; ENCODE_MINIBLOCK_SIZE];
    for block in rest.chunks(ENCODE_BLOCK_SIZE) {
        let mut min_delta = i32::MAX;
        for (dst, &val) in deltas.iter_mut().zip(block.iter()) {
            let d = val.wrapping_sub(prev);
            *dst = d;
            min_delta = min_delta.min(d);
            prev = val;
        }
        write_zigzag_i32(out, min_delta);

        let active_mbs = block.len().div_ceil(ENCODE_MINIBLOCK_SIZE);
        let mut bit_widths = [0_u8; ENCODE_MINIBLOCKS];
        for (mb_idx, bw_slot) in bit_widths[..active_mbs].iter_mut().enumerate() {
            let mb_start = mb_idx * ENCODE_MINIBLOCK_SIZE;
            let mb_end = (mb_start + ENCODE_MINIBLOCK_SIZE).min(block.len());
            let mut or_all = 0_u32;
            for &d in &deltas[mb_start..mb_end] {
                or_all |= d.wrapping_sub(min_delta).cast_unsigned();
            }
            *bw_slot = or_all.bit_width() as u8;
        }
        out.extend_from_slice(&bit_widths);

        for (mb_idx, &bw) in bit_widths[..active_mbs].iter().enumerate() {
            if bw == 0 {
                continue;
            }
            let mb_start = mb_idx * ENCODE_MINIBLOCK_SIZE;
            let mb_end = (mb_start + ENCODE_MINIBLOCK_SIZE).min(block.len());
            let mb_len = mb_end - mb_start;
            for (dst, &d) in rel[..mb_len].iter_mut().zip(&deltas[mb_start..mb_end]) {
                *dst = d.wrapping_sub(min_delta).cast_unsigned();
            }
            rel[mb_len..].fill(0);
            let byte_len = (ENCODE_MINIBLOCK_SIZE / 8) * usize::from(bw);
            let start = out.len();
            out.resize(start + byte_len, 0);
            pack_groups_u32(&rel, &mut out[start..], bw);
        }
    }
}

/// Encodes packed little-endian `INT32` bytes (`values_le.len() % 4 == 0`) directly into a
/// `DELTA_BINARY_PACKED` stream appended to `out` without allocating an intermediate `Vec<i32>`.
pub(crate) fn encode_delta_binary_packed_i32_bytes(values_le: &[u8], out: &mut Vec<u8>) {
    debug_assert!(values_le.len().is_multiple_of(4));
    let (chunks, _) = values_le.as_chunks::<4>();
    write_uleb128_u32(out, ENCODE_BLOCK_SIZE as u32);
    write_uleb128_u32(out, ENCODE_MINIBLOCKS as u32);
    debug_assert!(u32::try_from(chunks.len()).is_ok());
    write_uleb128_u32(out, chunks.len() as u32);
    let Some((&first_bytes, rest)) = chunks.split_first() else {
        write_zigzag_i32(out, 0);
        return;
    };
    let first = i32::from_le_bytes(first_bytes);
    write_zigzag_i32(out, first);
    if rest.is_empty() {
        return;
    }

    let mut prev = first;
    let mut deltas = [0_i32; ENCODE_BLOCK_SIZE];
    let mut rel = [0_u32; ENCODE_MINIBLOCK_SIZE];
    for block in rest.chunks(ENCODE_BLOCK_SIZE) {
        let mut min_delta = i32::MAX;
        for (dst, &raw) in deltas.iter_mut().zip(block.iter()) {
            let val = i32::from_le_bytes(raw);
            let d = val.wrapping_sub(prev);
            *dst = d;
            min_delta = min_delta.min(d);
            prev = val;
        }
        write_zigzag_i32(out, min_delta);

        let active_mbs = block.len().div_ceil(ENCODE_MINIBLOCK_SIZE);
        let mut bit_widths = [0_u8; ENCODE_MINIBLOCKS];
        for (mb_idx, bw_slot) in bit_widths[..active_mbs].iter_mut().enumerate() {
            let mb_start = mb_idx * ENCODE_MINIBLOCK_SIZE;
            let mb_end = (mb_start + ENCODE_MINIBLOCK_SIZE).min(block.len());
            let mut or_all = 0_u32;
            for &d in &deltas[mb_start..mb_end] {
                or_all |= d.wrapping_sub(min_delta).cast_unsigned();
            }
            *bw_slot = or_all.bit_width() as u8;
        }
        out.extend_from_slice(&bit_widths);

        for (mb_idx, &bw) in bit_widths[..active_mbs].iter().enumerate() {
            if bw == 0 {
                continue;
            }
            let mb_start = mb_idx * ENCODE_MINIBLOCK_SIZE;
            let mb_end = (mb_start + ENCODE_MINIBLOCK_SIZE).min(block.len());
            let mb_len = mb_end - mb_start;
            for (dst, &d) in rel[..mb_len].iter_mut().zip(&deltas[mb_start..mb_end]) {
                *dst = d.wrapping_sub(min_delta).cast_unsigned();
            }
            rel[mb_len..].fill(0);
            let byte_len = (ENCODE_MINIBLOCK_SIZE / 8) * usize::from(bw);
            let start = out.len();
            out.resize(start + byte_len, 0);
            pack_groups_u32(&rel, &mut out[start..], bw);
        }
    }
}

/// Encodes packed little-endian `INT64` bytes (`values_le.len() % 8 == 0`) directly into a
/// `DELTA_BINARY_PACKED` stream appended to `out` without allocating an intermediate `Vec<i64>`.
pub(crate) fn encode_delta_binary_packed_i64_bytes(values_le: &[u8], out: &mut Vec<u8>) {
    debug_assert!(values_le.len().is_multiple_of(8));
    let (chunks, _) = values_le.as_chunks::<8>();
    write_uleb128_u32(out, ENCODE_BLOCK_SIZE as u32);
    write_uleb128_u32(out, ENCODE_MINIBLOCKS as u32);
    debug_assert!(u32::try_from(chunks.len()).is_ok());
    write_uleb128_u32(out, chunks.len() as u32);
    let Some((&first_bytes, rest)) = chunks.split_first() else {
        write_zigzag_i64(out, 0);
        return;
    };
    let first = i64::from_le_bytes(first_bytes);
    write_zigzag_i64(out, first);
    if rest.is_empty() {
        return;
    }

    let mut prev = first;
    let mut deltas = [0_i64; ENCODE_BLOCK_SIZE];
    let mut rel = [0_u64; ENCODE_MINIBLOCK_SIZE];
    for block in rest.chunks(ENCODE_BLOCK_SIZE) {
        let mut min_delta = i64::MAX;
        for (dst, &raw) in deltas.iter_mut().zip(block.iter()) {
            let val = i64::from_le_bytes(raw);
            let d = val.wrapping_sub(prev);
            *dst = d;
            min_delta = min_delta.min(d);
            prev = val;
        }
        write_zigzag_i64(out, min_delta);

        let active_mbs = block.len().div_ceil(ENCODE_MINIBLOCK_SIZE);
        let mut bit_widths = [0_u8; ENCODE_MINIBLOCKS];
        for (mb_idx, bw_slot) in bit_widths[..active_mbs].iter_mut().enumerate() {
            let mb_start = mb_idx * ENCODE_MINIBLOCK_SIZE;
            let mb_end = (mb_start + ENCODE_MINIBLOCK_SIZE).min(block.len());
            let mut or_all = 0_u64;
            for &d in &deltas[mb_start..mb_end] {
                or_all |= d.wrapping_sub(min_delta).cast_unsigned();
            }
            *bw_slot = or_all.bit_width() as u8;
        }
        out.extend_from_slice(&bit_widths);

        for (mb_idx, &bw) in bit_widths[..active_mbs].iter().enumerate() {
            if bw == 0 {
                continue;
            }
            let mb_start = mb_idx * ENCODE_MINIBLOCK_SIZE;
            let mb_end = (mb_start + ENCODE_MINIBLOCK_SIZE).min(block.len());
            let mb_len = mb_end - mb_start;
            for (dst, &d) in rel[..mb_len].iter_mut().zip(&deltas[mb_start..mb_end]) {
                *dst = d.wrapping_sub(min_delta).cast_unsigned();
            }
            rel[mb_len..].fill(0);
            let byte_len = (ENCODE_MINIBLOCK_SIZE / 8) * usize::from(bw);
            let start = out.len();
            out.resize(start + byte_len, 0);
            pack_groups_u64(&rel, &mut out[start..], bw);
        }
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    //! Test support shared by the crate's unit tests: an encoder of `DELTA_BINARY_PACKED`
    //! streams, written from the format's description independently of the decoder.

    use super::DeltaValueType;
    use crate::primitives::pack_lsb_u64;
    use crate::primitives::varint::{
        write_uleb128_u64 as write_uleb128, write_zigzag_i64 as write_zigzag,
    };

    /// The `DELTA_BINARY_PACKED` `INT32` stream a writer makes of `values`.
    pub(crate) fn encode_i32_stream(values: &[i32]) -> Vec<u8> {
        let wide: Vec<i64> = values.iter().map(|&value| i64::from(value)).collect();
        DeltaStream::of_values(&wide, DeltaValueType::Int32).encode()
    }

    /// The `DELTA_LENGTH_BYTE_ARRAY` values section of `values`: their lengths, then their
    /// bytes.
    pub(crate) fn encode_delta_length_byte_array(values: &[&[u8]]) -> Vec<u8> {
        let lengths: Vec<i32> = values
            .iter()
            .map(|value| i32::try_from(value.len()).unwrap())
            .collect();
        let mut section = encode_i32_stream(&lengths);
        for value in values {
            section.extend_from_slice(value);
        }
        section
    }

    /// The `DELTA_BYTE_ARRAY` values section of `values`, each value's prefix the longest it
    /// shares with the one before it: prefix lengths, suffix lengths, then the suffixes.
    pub(crate) fn encode_delta_byte_array(values: &[&[u8]]) -> Vec<u8> {
        let mut prefix_lengths = Vec::with_capacity(values.len());
        let mut suffix_lengths = Vec::with_capacity(values.len());
        let mut suffixes = Vec::new();
        let mut previous: &[u8] = &[];
        for &value in values {
            let prefix_size = previous
                .iter()
                .zip(value)
                .take_while(|(previous_byte, byte)| previous_byte == byte)
                .count();
            let suffix = &value[prefix_size..];
            prefix_lengths.push(i32::try_from(prefix_size).unwrap());
            suffix_lengths.push(i32::try_from(suffix.len()).unwrap());
            suffixes.extend_from_slice(suffix);
            previous = value;
        }
        encode_delta_byte_array_lengths(&prefix_lengths, &suffix_lengths, &suffixes)
    }

    /// The `DELTA_BYTE_ARRAY` values section of the given lengths and suffixes, which need
    /// not agree: for malformed sections.
    pub(crate) fn encode_delta_byte_array_lengths(
        prefix_lengths: &[i32],
        suffix_lengths: &[i32],
        suffixes: &[u8],
    ) -> Vec<u8> {
        let mut section = encode_i32_stream(prefix_lengths);
        section.extend_from_slice(&encode_i32_stream(suffix_lengths));
        section.extend_from_slice(suffixes);
        section
    }

    /// One miniblock: its bit width, and every residual it packs (each delta less the
    /// block's min delta). Residuals past the stream's last value are padding.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct Miniblock {
        pub(crate) bit_width: u8,
        pub(crate) residuals: Vec<u64>,
    }

    /// One block: its min delta and the miniblocks that hold values. The rest of its
    /// miniblocks store only a bit width, `unused_bit_width`.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct Block {
        pub(crate) min_delta: i64,
        pub(crate) miniblocks: Vec<Miniblock>,
        pub(crate) unused_bit_width: u8,
    }

    /// A whole stream, as its header and blocks give it.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct DeltaStream {
        pub(crate) block_size: u32,
        pub(crate) miniblock_count: u32,
        pub(crate) value_count: u32,
        pub(crate) first_value: i64,
        pub(crate) blocks: Vec<Block>,
        /// Whether the last miniblock ends at the byte holding its last value's bits, unpadded.
        pub(crate) truncate_last: bool,
    }

    impl DeltaStream {
        /// The stream a writer makes of `values`: blocks of 128 values in 4 miniblocks, each
        /// miniblock packed at the narrowest bit width its residuals take, its padding zero.
        pub(crate) fn of_values(values: &[i64], value_type: DeltaValueType) -> Self {
            let mask = value_mask(value_type);
            let deltas: Vec<u64> = values
                .windows(2)
                .map(|pair| pair[1].wrapping_sub(pair[0]).cast_unsigned() & mask)
                .collect();
            let blocks = deltas
                .chunks(128)
                .map(|block| {
                    // The min delta as a signed value of the values' width.
                    let min_delta = block
                        .iter()
                        .map(|&delta| signed(delta, value_type))
                        .min()
                        .unwrap_or(0);
                    let miniblocks = block
                        .chunks(32)
                        .map(|miniblock| {
                            let mut residuals: Vec<u64> = miniblock
                                .iter()
                                .map(|&delta| delta.wrapping_sub(min_delta.cast_unsigned()) & mask)
                                .collect();
                            let widest = residuals.iter().copied().max().unwrap_or(0);
                            let bit_width = u8::try_from(64 - widest.leading_zeros()).unwrap();
                            residuals.resize(32, 0);
                            Miniblock {
                                bit_width,
                                residuals,
                            }
                        })
                        .collect();
                    Block {
                        min_delta,
                        miniblocks,
                        unused_bit_width: 0,
                    }
                })
                .collect();
            Self {
                block_size: 128,
                miniblock_count: 4,
                value_count: u32::try_from(values.len()).unwrap(),
                first_value: values.first().copied().unwrap_or(0),
                blocks,
                truncate_last: false,
            }
        }

        /// The values the stream holds, as the low bits of `u64`s, summed naively.
        pub(crate) fn values(&self, value_type: DeltaValueType) -> Vec<u64> {
            let mask = value_mask(value_type);
            let mut values = Vec::with_capacity(self.value_count as usize);
            if self.value_count == 0 {
                return values;
            }
            let mut last = self.first_value.cast_unsigned() & mask;
            values.push(last);
            for block in &self.blocks {
                for miniblock in &block.miniblocks {
                    for &residual in &miniblock.residuals {
                        if values.len() == self.value_count as usize {
                            return values;
                        }
                        let delta = block.min_delta.cast_unsigned().wrapping_add(residual);
                        last = last.wrapping_add(delta) & mask;
                        values.push(last);
                    }
                }
            }
            values
        }

        /// The stream's bytes.
        pub(crate) fn encode(&self) -> Vec<u8> {
            let mut out = Vec::new();
            write_uleb128(&mut out, u64::from(self.block_size));
            write_uleb128(&mut out, u64::from(self.miniblock_count));
            write_uleb128(&mut out, u64::from(self.value_count));
            write_zigzag(&mut out, self.first_value);
            let miniblock_value_count = (self.block_size / self.miniblock_count) as usize;
            let mut deltas_left = (self.value_count as usize).saturating_sub(1);
            for block in &self.blocks {
                write_zigzag(&mut out, block.min_delta);
                for index in 0..self.miniblock_count as usize {
                    let bit_width = block
                        .miniblocks
                        .get(index)
                        .map_or(block.unused_bit_width, |miniblock| miniblock.bit_width);
                    out.push(bit_width);
                }
                for miniblock in &block.miniblocks {
                    let packed = pack_lsb_u64(&miniblock.residuals, miniblock.bit_width);
                    let used = deltas_left.min(miniblock_value_count);
                    deltas_left -= used;
                    if deltas_left == 0 && self.truncate_last {
                        let size = (used * usize::from(miniblock.bit_width)).div_ceil(8);
                        out.extend_from_slice(&packed[..size]);
                    } else {
                        out.extend_from_slice(&packed);
                    }
                }
            }
            out
        }
    }

    /// The bits of a value of `value_type`.
    const fn value_mask(value_type: DeltaValueType) -> u64 {
        match value_type {
            DeltaValueType::Int32 => u32::MAX as u64,
            DeltaValueType::Int64 => u64::MAX,
        }
    }

    /// `bits`, a value of `value_type`, sign-extended.
    fn signed(bits: u64, value_type: DeltaValueType) -> i64 {
        match value_type {
            DeltaValueType::Int32 => i64::from(u32::try_from(bits).unwrap().cast_signed()),
            DeltaValueType::Int64 => bits.cast_signed(),
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::test_support::{Block, DeltaStream, Miniblock};
    use super::*;
    use crate::primitives::varint::{
        write_uleb128_u64 as write_uleb128, write_zigzag_i64 as write_zigzag,
    };

    /// `values` (the low bits of each) as little-endian bytes of `value_type`'s width.
    fn value_bytes(values: &[u64], value_type: DeltaValueType) -> Vec<u8> {
        let size = value_type.value_size();
        values
            .iter()
            .flat_map(|value| value.to_le_bytes()[..size].to_vec())
            .collect()
    }

    /// Decodes every value of `input` at once.
    fn decode_all(input: &[u8], value_type: DeltaValueType) -> Result<Vec<u8>, DeltaError> {
        let mut decoder = DeltaDecoder::new(input, value_type)?;
        let mut out = vec![0xA5; decoder.value_count() as usize * value_type.value_size()];
        decoder.decode(input, &mut out)?;
        assert_eq!(decoder.value_count_left(), 0);
        Ok(out)
    }

    /// A deterministic stream of random words from `seed` (`SplitMix64`).
    fn words(seed: u64) -> impl FnMut() -> u64 {
        let mut state = seed;
        move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    /// Bit widths every generated stream draws from often: the edges of each lane width.
    const EDGE_BIT_WIDTHS: [u8; 13] = [0, 1, 2, 7, 8, 13, 16, 31, 32, 33, 47, 63, 64];

    /// A legal stream of `value_count` random values of `value_type`, in blocks of
    /// `128 * block_factor` values split into a divisor of the allowed miniblock counts
    /// chosen by `divisor_pick`, with per-miniblock bit widths drawn from `seed`.
    fn random_stream(
        value_type: DeltaValueType,
        block_factor: u32,
        divisor_pick: usize,
        value_count: u32,
        seed: u64,
        truncate_last: bool,
    ) -> DeltaStream {
        let mut random = words(seed);
        let block_size = 128 * block_factor;
        // A miniblock holds a multiple of 32 values: the count divides `block_size / 32`.
        let divisors: Vec<u32> = (1..=block_size / 32)
            .filter(|count| (block_size / 32).is_multiple_of(*count))
            .collect();
        let miniblock_count = divisors[divisor_pick % divisors.len()];
        let miniblock_value_count = (block_size / miniblock_count) as usize;
        let bit_width_max = match value_type {
            DeltaValueType::Int32 => 32,
            DeltaValueType::Int64 => 64,
        };
        let header_value = |next_word: &mut dyn FnMut() -> u64| -> i64 {
            let word = next_word();
            let value = match word % 8 {
                0 => 0,
                1 => i64::MIN,
                2 => i64::MAX,
                3 => -1,
                _ => (word >> 3).cast_signed(),
            };
            match value_type {
                // A 32-bit stream's header values are 32-bit values.
                DeltaValueType::Int32 => i64::from(i32::from_le_bytes(
                    value.to_le_bytes()[..4].try_into().unwrap(),
                )),
                DeltaValueType::Int64 => value,
            }
        };
        let first_value = header_value(&mut random);
        let mut deltas_left = (value_count as usize).saturating_sub(1);
        let mut blocks = Vec::new();
        while deltas_left > 0 {
            let min_delta = header_value(&mut random);
            let in_block = deltas_left.min(block_size as usize);
            deltas_left -= in_block;
            let miniblocks = (0..in_block.div_ceil(miniblock_value_count))
                .map(|_| {
                    let word = random();
                    let bit_width = if word.is_multiple_of(2) {
                        EDGE_BIT_WIDTHS[usize::try_from((word >> 1) % 13).unwrap()]
                    } else {
                        u8::try_from((word >> 1) % 65).unwrap()
                    }
                    .min(bit_width_max);
                    let mask = if bit_width == 0 {
                        0
                    } else {
                        u64::MAX >> (64 - bit_width)
                    };
                    let residuals = (0..miniblock_value_count)
                        .map(|_| random() & mask)
                        .collect();
                    Miniblock {
                        bit_width,
                        residuals,
                    }
                })
                .collect();
            blocks.push(Block {
                min_delta,
                miniblocks,
                unused_bit_width: u8::try_from(random() % 256).unwrap(),
            });
        }
        DeltaStream {
            block_size,
            miniblock_count,
            value_count,
            first_value,
            blocks,
            truncate_last,
        }
    }

    fn arb_value_type() -> impl Strategy<Value = DeltaValueType> {
        prop_oneof![Just(DeltaValueType::Int32), Just(DeltaValueType::Int64)]
    }

    proptest! {
        #[test]
        fn random_legal_streams_match_reference(
            value_type in arb_value_type(),
            block_factor in 1_u32..=4,
            divisor_pick in 0_usize..8,
            value_count in prop_oneof![0_u32..3, 120_u32..140, 250_u32..270, 0_u32..1200],
            seed in any::<u64>(),
            truncate_last in any::<bool>(),
            steps in prop::collection::vec((any::<bool>(), 1_u32..300), 1..12),
        ) {
            let stream = random_stream(
                value_type, block_factor, divisor_pick, value_count, seed, truncate_last,
            );
            let encoded = stream.encode();
            let expected = value_bytes(&stream.values(value_type), value_type);
            let size = value_type.value_size();
            // One read of every value.
            prop_assert_eq!(&decode_all(&encoded, value_type)?, &expected);

            // Reads and skips of any length, cut anywhere, read what one read does.
            let mut decoder = DeltaDecoder::new(&encoded, value_type)?;
            let mut done = 0_u32;
            let mut index = 0_usize;
            while done < value_count {
                let (is_read, length) = steps[index % steps.len()];
                index += 1;
                let take = length.min(value_count - done);
                let start = done as usize * size;
                if is_read {
                    let mut out = vec![0_u8; take as usize * size];
                    decoder.decode(&encoded, &mut out)?;
                    prop_assert_eq!(&out[..], &expected[start..start + out.len()]);
                } else {
                    decoder.skip(&encoded, take)?;
                }
                done += take;
                prop_assert_eq!(decoder.value_count_left(), value_count - done);
            }
            // The stream ends with its last miniblock, padded or cut short.
            if truncate_last {
                prop_assert!(decoder.size_read() >= encoded.len() as u64);
            } else {
                prop_assert_eq!(decoder.size_read(), encoded.len() as u64);
            }
            // A value past the last is missing.
            let mut one = vec![0_u8; size];
            let read = u64::from(value_count) + 1;
            prop_assert_eq!(
                decoder.decode(&encoded, &mut one),
                Err(DeltaError::ValueCount { value_count, read })
            );
            prop_assert_eq!(
                decoder.skip(&encoded, 1),
                Err(DeltaError::ValueCount { value_count, read })
            );
        }
    }

    #[test]
    fn an_empty_stream_holds_no_values() {
        for value_type in [DeltaValueType::Int32, DeltaValueType::Int64] {
            let mut decoder = DeltaDecoder::new(&[], value_type).unwrap();
            assert_eq!(decoder.value_count(), 0);
            assert_eq!(decoder.size_read(), 0);
            decoder.decode(&[], &mut []).unwrap();
            decoder.skip(&[], 0).unwrap();
            let mut one = [0_u8; 8];
            assert_eq!(
                decoder.decode(&[], &mut one[..value_type.value_size()]),
                Err(DeltaError::ValueCount {
                    value_count: 0,
                    read: 1
                })
            );
        }
    }

    /// A header of `block_size`, `miniblock_count`, `value_count`, and `first_value`.
    fn header(
        block_size: u64,
        miniblock_count: u64,
        value_count: u64,
        first_value: i64,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        write_uleb128(&mut out, block_size);
        write_uleb128(&mut out, miniblock_count);
        write_uleb128(&mut out, value_count);
        write_zigzag(&mut out, first_value);
        out
    }

    #[test]
    fn malformed_headers_are_errors() {
        use DeltaValueType::{Int32, Int64};
        let shape = |block_size, miniblock_count| DeltaError::InvalidBlockShape {
            block_size,
            miniblock_count,
        };
        let full = header(128, 4, 9, 1);
        // Every cut of a header is truncated.
        for cut in 1..full.len() {
            assert_eq!(
                DeltaDecoder::new(&full[..cut], Int64),
                Err(DeltaError::UnexpectedEof),
                "cut {cut}"
            );
        }
        let cases: Vec<(Vec<u8>, DeltaValueType, DeltaError)> = vec![
            (header(0, 4, 9, 1), Int64, shape(0, 4)),
            (header(64, 2, 9, 1), Int64, shape(64, 2)),
            (header(128, 0, 9, 1), Int64, shape(128, 0)),
            (header(128, 3, 9, 1), Int64, shape(128, 3)),
            // Miniblocks of 16 values.
            (header(128, 8, 9, 1), Int64, shape(128, 8)),
            (header(1 << 32, 4, 9, 1), Int64, DeltaError::HeaderOverflow),
            (
                header(128, 1 << 32, 9, 1),
                Int64,
                DeltaError::HeaderOverflow,
            ),
            (
                header(128, 4, 1 << 32, 1),
                Int64,
                DeltaError::HeaderOverflow,
            ),
            (header(128, 4, 9, 1 << 31), Int32, DeltaError::ValueOverflow),
            (
                header(128, 4, 9, -(1 << 31) - 1),
                Int32,
                DeltaError::ValueOverflow,
            ),
            // Eleven bytes, and ten whose last holds more than bit 63.
            (vec![0x80; 11], Int64, DeltaError::HeaderOverflow),
            (
                [vec![0xFF; 9], vec![0x02]].concat(),
                Int64,
                DeltaError::HeaderOverflow,
            ),
        ];
        for (input, value_type, expected) in cases {
            assert_eq!(
                DeltaDecoder::new(&input, value_type),
                Err(expected),
                "{input:?}"
            );
        }
        // The widest varints that fit are read: a 64-bit first value of `i64::MIN`, ten bytes.
        let widest = header(128, 4, 1, i64::MIN);
        assert_eq!(widest.len(), 3 + 1 + 10);
        let mut decoder = DeltaDecoder::new(&widest, Int64).unwrap();
        let mut out = [0_u8; 8];
        decoder.decode(&widest, &mut out).unwrap();
        assert_eq!(i64::from_le_bytes(out), i64::MIN);
        // And a 32-bit stream's edges.
        for edge in [i64::from(i32::MIN), i64::from(i32::MAX)] {
            DeltaDecoder::new(&header(128, 4, 1, edge), Int32).unwrap();
        }
    }

    /// The values of a stream of `header` and one block, `block`, read at once.
    fn decode_block(
        header_bytes: &[u8],
        block: &[u8],
        value_type: DeltaValueType,
    ) -> Result<Vec<u8>, DeltaError> {
        decode_all(&[header_bytes, block].concat(), value_type)
    }

    #[test]
    fn malformed_blocks_are_errors() {
        use DeltaValueType::{Int32, Int64};
        let two = header(128, 4, 2, 0);
        let width = |bit_width, bit_width_max| DeltaError::InvalidBitWidth {
            bit_width,
            bit_width_max,
        };
        // A min delta and four widths, then one miniblock of 32 values at that width.
        let block = |min_delta: i64, bit_width: u8| {
            let mut out = Vec::new();
            write_zigzag(&mut out, min_delta);
            out.extend([bit_width, 0, 0, 0]);
            out.extend(vec![0xFF_u8; 4 * usize::from(bit_width)]);
            out
        };
        assert_eq!(decode_block(&two, &block(0, 33), Int32), Err(width(33, 32)));
        assert_eq!(decode_block(&two, &block(0, 65), Int64), Err(width(65, 64)));
        decode_block(&two, &block(0, 32), Int32).unwrap();
        decode_block(&two, &block(0, 64), Int64).unwrap();
        assert_eq!(
            decode_block(&two, &block(1 << 31, 1), Int32),
            Err(DeltaError::ValueOverflow)
        );
        // A block cut inside its min delta or its widths.
        let whole = block(-300, 3);
        for cut in [0, 1, 2, 4] {
            assert_eq!(
                decode_block(&two, &whole[..cut], Int64),
                Err(DeltaError::UnexpectedEof),
                "cut {cut}"
            );
        }
        // A miniblock that stops before the bits of its one value.
        assert_eq!(
            decode_block(&two, &whole[..6], Int64),
            Err(DeltaError::UnexpectedEof)
        );
        // Its value's three bits are in the first byte, so the rest may be cut.
        decode_block(&two, &whole[..7], Int64).unwrap();
        // An unneeded miniblock's bit width is never read, whatever it is.
        let mut unneeded = whole.clone();
        unneeded[4] = 0xEE;
        decode_block(&two, &unneeded, Int64).unwrap();
        // Values past the header's count are missing, read or skipped.
        let input = [&two[..], &whole[..]].concat();
        let mut decoder = DeltaDecoder::new(&input, Int64).unwrap();
        let mut three = [0_u8; 24];
        assert_eq!(
            decoder.decode(&input, &mut three),
            Err(DeltaError::ValueCount {
                value_count: 2,
                read: 3
            })
        );
        assert_eq!(
            decoder.skip(&input, 3),
            Err(DeltaError::ValueCount {
                value_count: 2,
                read: 3
            })
        );
    }

    #[test]
    fn a_value_count_error_reports_reads_past_a_u32() {
        // One value read, then a skip of `u32::MAX` more: the read is one past a `u32`,
        // which the error once saturated at `u32::MAX`.
        let input = test_support::encode_i32_stream(&[1, 2, 3]);
        let mut decoder = DeltaDecoder::new(&input, DeltaValueType::Int32).unwrap();
        let mut first = [0_u8; 4];
        decoder.decode(&input, &mut first).unwrap();
        assert_eq!(
            decoder.skip(&input, u32::MAX),
            Err(DeltaError::ValueCount {
                value_count: 3,
                read: u64::from(u32::MAX) + 1
            })
        );
    }

    #[test]
    fn a_read_resumes_inside_a_group_at_every_width() {
        // 1 + 64 values in one block of two 32-value miniblocks, at every width, read in
        // pieces of 1, 3, and 5 values, then skipped in the same pieces before one read.
        for (value_type, bit_width_max) in
            [(DeltaValueType::Int32, 32), (DeltaValueType::Int64, 64)]
        {
            for bit_width in 0..=bit_width_max {
                let mask = if bit_width == 0 {
                    0
                } else {
                    u64::MAX >> (64 - bit_width)
                };
                let mut random = words(u64::from(bit_width));
                let miniblock = |next_word: &mut dyn FnMut() -> u64| Miniblock {
                    bit_width,
                    residuals: (0..32).map(|_| next_word() & mask).collect(),
                };
                let stream = DeltaStream {
                    block_size: 128,
                    miniblock_count: 4,
                    value_count: 65,
                    first_value: -3,
                    blocks: vec![Block {
                        min_delta: -9,
                        miniblocks: vec![miniblock(&mut random), miniblock(&mut random)],
                        unused_bit_width: 0,
                    }],
                    truncate_last: false,
                };
                let encoded = stream.encode();
                let expected = value_bytes(&stream.values(value_type), value_type);
                let size = value_type.value_size();
                for piece in [1_usize, 3, 5] {
                    let mut decoder = DeltaDecoder::new(&encoded, value_type).unwrap();
                    let mut got = Vec::new();
                    while got.len() < expected.len() {
                        let take = piece.min((expected.len() - got.len()) / size);
                        let mut out = vec![0_u8; take * size];
                        decoder.decode(&encoded, &mut out).unwrap();
                        got.extend(out);
                    }
                    assert_eq!(
                        got, expected,
                        "{value_type:?} width {bit_width} piece {piece}"
                    );
                    let mut skip_decoder = DeltaDecoder::new(&encoded, value_type).unwrap();
                    let mut skip_count = 0;
                    while skip_count + piece < 65 {
                        skip_decoder
                            .skip(&encoded, u32::try_from(piece).unwrap())
                            .unwrap();
                        skip_count += piece;
                    }
                    let mut out = vec![0_u8; (65 - skip_count) * size];
                    skip_decoder.decode(&encoded, &mut out).unwrap();
                    assert_eq!(
                        out,
                        expected[skip_count * size..],
                        "{value_type:?} width {bit_width}"
                    );
                }
            }
        }
    }

    #[test]
    fn end_offset_steps_over_the_blocks_holding_values() {
        for value_type in [DeltaValueType::Int32, DeltaValueType::Int64] {
            for count in [0_i64, 1, 2, 31, 32, 33, 127, 128, 129, 300] {
                let values: Vec<i64> = (0..count).map(|index| (index * 7) % 19).collect();
                let mut encoded = DeltaStream::of_values(&values, value_type).encode();
                let end = u32::try_from(encoded.len()).unwrap();
                encoded.extend_from_slice(b"bytes after the stream");
                assert_eq!(
                    DeltaDecoder::new_with_end_offset(&encoded, value_type).map(|(_, off)| off),
                    Ok(end),
                    "{value_type:?}, {count} values"
                );
            }
        }
    }

    #[test]
    fn end_offset_ignores_the_widths_of_miniblocks_holding_no_values() {
        // Header (128, 4, 4 values, first 1) in 5 bytes, then the block's min delta 1 in one:
        // the four bit widths start at byte 6. Three deltas fill only the first miniblock.
        let mut encoded = DeltaStream::of_values(&[1, 2, 3, 4], DeltaValueType::Int32).encode();
        let bit_widths_start = 6;
        encoded[bit_widths_start + 1] = 99;
        encoded[bit_widths_start + 2] = 255;
        encoded[bit_widths_start + 3] = 33;
        assert_eq!(
            DeltaDecoder::new_with_end_offset(&encoded, DeltaValueType::Int32).map(|(_, off)| off),
            Ok(u32::try_from(encoded.len()).unwrap())
        );
    }

    #[test]
    fn end_offset_rejects_what_decoding_rejects() {
        let encoded = DeltaStream::of_values(&[1, 2, 3, 4], DeltaValueType::Int32).encode();
        // The block's data cut short, and its bit widths cut off.
        assert_eq!(
            DeltaDecoder::new_with_end_offset(&encoded[..encoded.len() - 1], DeltaValueType::Int32)
                .map(|(_, off)| off),
            Err(DeltaError::UnexpectedEof)
        );
        assert_eq!(
            DeltaDecoder::new_with_end_offset(&encoded[..7], DeltaValueType::Int32)
                .map(|(_, off)| off),
            Err(DeltaError::UnexpectedEof)
        );
        // The first miniblock, which holds values, wider than 32 bits.
        let mut wide = encoded.clone();
        wide[6] = 33;
        assert_eq!(
            DeltaDecoder::new_with_end_offset(&wide, DeltaValueType::Int32).map(|(_, off)| off),
            Err(DeltaError::InvalidBitWidth {
                bit_width: 33,
                bit_width_max: 32,
            })
        );
        // A min delta outside the 32-bit range.
        let mut out_of_range = encoded[..5].to_vec();
        write_zigzag(&mut out_of_range, i64::from(i32::MAX) + 1);
        out_of_range.extend_from_slice(&encoded[6..]);
        assert_eq!(
            DeltaDecoder::new_with_end_offset(&out_of_range, DeltaValueType::Int32)
                .map(|(_, off)| off),
            Err(DeltaError::ValueOverflow)
        );
    }

    #[test]
    #[should_panic(expected = "assertion `left == right` failed")]
    fn decode_int32_panics_on_misaligned_dst() {
        let encoded = DeltaStream::of_values(&[1, 2], DeltaValueType::Int32).encode();
        let mut decoder = DeltaDecoder::new(&encoded, DeltaValueType::Int32).unwrap();
        let mut misaligned = [0_u8; 5];
        let _ = decoder.decode(&encoded, &mut misaligned);
    }

    #[test]
    #[should_panic(expected = "assertion `left == right` failed")]
    fn decode_int64_panics_on_misaligned_dst() {
        let encoded = DeltaStream::of_values(&[1, 2], DeltaValueType::Int64).encode();
        let mut decoder = DeltaDecoder::new(&encoded, DeltaValueType::Int64).unwrap();
        let mut misaligned = [0_u8; 9];
        let _ = decoder.decode(&encoded, &mut misaligned);
    }

    #[test]
    fn decode_narrow_matches_truncated_int32_across_widths_and_batches() {
        // Covers constant zero-delta, constant non-zero delta, narrow bit-packed deltas,
        // full-width 32-bit deltas, negative values, and partial-group resumption.
        let mut values: Vec<i64> = Vec::new();
        values.extend(std::iter::repeat_n(42_i64, 96));
        values.extend((0..96_i64).map(|i| -100 + i * 3));
        values.extend((0..96_i64).map(|i| (i * 137) % 30_000 - 15_000));
        values.extend((0..64_i64).map(|i| if i % 2 == 0 { 10_000 } else { -10_000 }));
        let encoded = DeltaStream::of_values(&values, DeltaValueType::Int32).encode();

        let expected_1: Vec<u8> = values
            .iter()
            .map(|&v| (v as i32).to_le_bytes()[0])
            .collect();
        let expected_2: Vec<u8> = values
            .iter()
            .flat_map(|&v| {
                let le = (v as i32).to_le_bytes();
                [le[0], le[1]]
            })
            .collect();

        for batch in [1_usize, 3, 7, 13, 32, 128, values.len()] {
            let mut d1 = DeltaDecoder::new(&encoded, DeltaValueType::Int32).unwrap();
            let mut got_1 = vec![0_u8; values.len()];
            for chunk in got_1.chunks_mut(batch) {
                d1.decode_narrow_1(&encoded, chunk).unwrap();
            }
            assert_eq!(got_1, expected_1, "narrow_1 batch={batch}");
            d1.check_values_read().unwrap();

            let mut d2 = DeltaDecoder::new(&encoded, DeltaValueType::Int32).unwrap();
            let mut got_2 = vec![0_u8; values.len() * 2];
            for chunk in got_2.chunks_mut(batch * 2) {
                d2.decode_narrow_2(&encoded, chunk).unwrap();
            }
            assert_eq!(got_2, expected_2, "narrow_2 batch={batch}");
            d2.check_values_read().unwrap();
        }
    }

    #[test]
    #[should_panic(expected = "assertion `left == right` failed")]
    fn decode_narrow_2_panics_on_misaligned_dst() {
        let encoded = DeltaStream::of_values(&[1, 2], DeltaValueType::Int32).encode();
        let mut decoder = DeltaDecoder::new(&encoded, DeltaValueType::Int32).unwrap();
        let mut misaligned = [0_u8; 3];
        let _ = decoder.decode_narrow_2(&encoded, &mut misaligned);
    }
}
