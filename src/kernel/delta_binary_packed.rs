//! Decoding Parquet `DELTA_BINARY_PACKED` streams of 32- and 64-bit integers.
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

use super::bitpack::{unpack_groups_u32, unpack_groups_u64};
use super::errors::DeltaError;

/// Values in a bit-packed group: 8, so a group of any bit width ends on a byte.
const GROUP_VALUE_COUNT: usize = 8;

// Miniblocks hold a multiple of 32 values, so every one starts on a group.
const _: () = assert!(32 % GROUP_VALUE_COUNT == 0);

/// Deltas unpacked onto the stack at a time: 1 KiB of 64-bit deltas, and a whole
/// miniblock of the 32 or 64 values every known writer puts in one.
const UNPACK_VALUE_COUNT: usize = 128;

/// Bytes in the longest ULEB128 varint of a 64-bit value.
const VARINT_SIZE_MAX: usize = 10;

/// The values of a `DELTA_BINARY_PACKED` stream: the physical types that allow the
/// encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaValueType {
    /// `INT32`: 4-byte values, deltas of up to 32 bits.
    Int32,
    /// `INT64`: 8-byte values, deltas of up to 64 bits.
    Int64,
}

impl DeltaValueType {
    /// Bytes in one value as written out: 4 or 8.
    #[must_use]
    pub const fn value_size(self) -> usize {
        match self {
            Self::Int32 => 4,
            Self::Int64 => 8,
        }
    }
}

/// Stateful, borrow-free decoder of one `DELTA_BINARY_PACKED` stream.
///
/// Holds no per-block arrays: a miniblock's bit width is read from the stream as the
/// miniblock is reached, and the number of miniblocks in a block, which the format does
/// not bound, costs nothing but the bytes of their widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaDecoder {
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
    pub const fn empty(value_type: DeltaValueType) -> Self {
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
    pub fn new(input: &[u8], value_type: DeltaValueType) -> Result<Self, DeltaError> {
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
    pub const fn value_count(&self) -> u32 {
        self.value_count
    }

    /// The type of the stream's values.
    #[must_use]
    pub const fn value_type(&self) -> DeltaValueType {
        self.value_type
    }

    /// Values not yet read or skipped.
    #[must_use]
    pub const fn value_count_left(&self) -> u32 {
        self.value_count_left
    }

    /// Checks that every value of the stream was read or skipped, as a page's last row
    /// requires of the stream of its values.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaError::ValueCount`] if any value is left.
    pub const fn check_values_read(&self) -> Result<(), DeltaError> {
        if self.value_count_left > 0 {
            return Err(DeltaError::ValueCount {
                value_count: self.value_count,
                read: self.value_count - self.value_count_left,
            });
        }
        Ok(())
    }

    /// The bytes of the stream through the end of the miniblock the next value is in, or
    /// through the last group read when none is: once every value is read, where the
    /// stream ends. A writer pads the last miniblock to its full size, which this counts;
    /// one that does not ends its stream before this.
    #[must_use]
    pub const fn size_read(&self) -> u64 {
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
    /// # Errors
    ///
    /// Returns [`DeltaError`] if any block header is truncated, a 32-bit block's
    /// minimum delta overflows `i32`, an active miniblock's bit width exceeds the value
    /// width, or the active miniblocks extend past `input`.
    pub fn end_offset(&self, input: &[u8]) -> Result<u32, DeltaError> {
        match self.value_type {
            DeltaValueType::Int32 => self.end_offset_typed::<u32>(input),
            DeltaValueType::Int64 => self.end_offset_typed::<u64>(input),
        }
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
    /// # Errors
    ///
    /// Returns [`DeltaError`] if the stream holds fewer values than asked for, is
    /// truncated, or gives a miniblock a bit width wider than its values.
    pub fn decode(&mut self, input: &[u8], dst: &mut [u8]) -> Result<(), DeltaError> {
        match self.value_type {
            DeltaValueType::Int32 => {
                let (values, rest) = dst.as_chunks_mut::<4>();
                debug_assert_eq!(rest.len(), 0);
                self.decode_typed::<u32>(input, values)
            }
            DeltaValueType::Int64 => {
                let (values, rest) = dst.as_chunks_mut::<8>();
                debug_assert_eq!(rest.len(), 0);
                self.decode_typed::<u64>(input, values)
            }
        }
    }

    /// Passes over the next `count` values of `input`, summing their deltas to keep the
    /// last value without writing any.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaError`] as [`Self::decode`] does.
    pub fn skip(&mut self, input: &[u8], count: u32) -> Result<(), DeltaError> {
        match self.value_type {
            DeltaValueType::Int32 => self.skip_typed::<u32>(input, count),
            DeltaValueType::Int64 => self.skip_typed::<u64>(input, count),
        }
    }

    fn decode_typed<T: DeltaInt>(
        &mut self,
        input: &[u8],
        dst: &mut [T::Bytes],
    ) -> Result<(), DeltaError> {
        let count = self.take_count(dst.len())?;
        let mut rest = dst;
        if self.is_first_pending()
            && let Some((first, tail)) = std::mem::take(&mut rest).split_first_mut()
        {
            *first = T::from_bits(self.last_value).to_le();
            rest = tail;
        }
        // Zeroed once a call rather than once a miniblock.
        let mut deltas = [T::default(); UNPACK_VALUE_COUNT];
        // Each pass reads at least one value of `dst`.
        while !rest.is_empty() {
            if self.miniblock_value_count_left == 0 {
                self.next_miniblock::<T>(input)?;
            }
            let take = rest.len().min(self.miniblock_value_count_left as usize);
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(take);
            let sink = &mut WriteValues::<T> { dst: head };
            self.walk_miniblock::<T, _>(input, take, sink, &mut deltas)?;
            rest = tail;
        }
        self.value_count_left -= count;
        Ok(())
    }

    fn skip_typed<T: DeltaInt>(&mut self, input: &[u8], count: u32) -> Result<(), DeltaError> {
        self.take_count(count as usize)?;
        let mut rest = count;
        if self.is_first_pending() && rest > 0 {
            // The first value is already the last one.
            rest -= 1;
        }
        let mut deltas = [T::default(); UNPACK_VALUE_COUNT];
        // Each pass passes over at least one value.
        while rest > 0 {
            if self.miniblock_value_count_left == 0 {
                self.next_miniblock::<T>(input)?;
            }
            let take = rest.min(self.miniblock_value_count_left);
            self.walk_miniblock::<T, _>(input, take as usize, &mut SumValues, &mut deltas)?;
            rest -= take;
        }
        self.value_count_left -= count;
        Ok(())
    }

    /// `count` as a `u32`, when the stream has that many values left.
    fn take_count(&self, count: usize) -> Result<u32, DeltaError> {
        match u32::try_from(count) {
            Ok(count) if count <= self.value_count_left => Ok(count),
            Ok(_) | Err(_) => {
                let read_before = self.value_count - self.value_count_left;
                let read = u32::try_from(count)
                    .unwrap_or(u32::MAX)
                    .saturating_add(read_before);
                Err(DeltaError::ValueCount {
                    value_count: self.value_count,
                    read,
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
                    // Whole groups whose bytes are all in `input`, unpacked a run at a
                    // time.
                    let mut groups_left = group_count;
                    // Each pass unpacks at least one group.
                    while groups_left > 0 {
                        let run_groups = groups_left.min(UNPACK_VALUE_COUNT / GROUP_VALUE_COUNT);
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
            self.position = u32::try_from(position).unwrap_or(u32::MAX);
        }
        self.miniblock_value_count_left -= u32::try_from(count).unwrap_or(0);
        self.last_value = last.to_bits();
        Ok(())
    }
}

/// What a walk over a miniblock does with its deltas: write the values they add up to,
/// or only sum them.
trait DeltaSink<T: DeltaInt> {
    /// Takes the next `deltas` (each less the min delta), and returns the last value
    /// after them.
    fn deltas(&mut self, deltas: &[T], min_delta: T, last: T) -> T;
    /// Takes the next `count` deltas of a miniblock of bit width 0, each the min delta,
    /// and returns the last value after them.
    fn constant(&mut self, count: usize, min_delta: T, last: T) -> T;
}

/// Writes the values the deltas add up to into `dst`, front to back.
struct WriteValues<'a, T: DeltaInt> {
    dst: &'a mut [T::Bytes],
}

impl<T: DeltaInt> WriteValues<'_, T> {
    /// The next `count` values of `dst`, which are taken off it.
    fn next(&mut self, count: usize) -> &mut [T::Bytes] {
        let (head, tail) = std::mem::take(&mut self.dst).split_at_mut(count);
        self.dst = tail;
        head
    }
}

impl<T: DeltaInt> DeltaSink<T> for WriteValues<'_, T> {
    fn deltas(&mut self, deltas: &[T], min_delta: T, last: T) -> T {
        let dst = self.next(deltas.len());
        let (groups, deltas_rest) = deltas.as_chunks::<GROUP_VALUE_COUNT>();
        let (value_groups, values_rest) = dst.as_chunks_mut::<GROUP_VALUE_COUNT>();
        let mut last = last;
        // A group's sums are taken apart from `last`, so the chain from one value to the
        // next is one add a group rather than one a value, and groups overlap.
        for (group, values) in groups.iter().zip(value_groups) {
            let mut sums = [T::default(); GROUP_VALUE_COUNT];
            let mut sum = T::default();
            for (partial, delta) in sums.iter_mut().zip(group) {
                sum = sum.wrapping_add(min_delta.wrapping_add(*delta));
                *partial = sum;
            }
            for (value, partial) in values.iter_mut().zip(sums) {
                *value = last.wrapping_add(partial).to_le();
            }
            last = last.wrapping_add(sum);
        }
        for (delta, value) in deltas_rest.iter().zip(values_rest) {
            last = last.wrapping_add(min_delta.wrapping_add(*delta));
            *value = last.to_le();
        }
        last
    }

    fn constant(&mut self, count: usize, min_delta: T, last: T) -> T {
        let mut last = last;
        for value in self.next(count) {
            last = last.wrapping_add(min_delta);
            *value = last.to_le();
        }
        last
    }
}

/// Sums the deltas into the last value, writing nothing.
struct SumValues;

impl<T: DeltaInt> DeltaSink<T> for SumValues {
    fn deltas(&mut self, deltas: &[T], min_delta: T, last: T) -> T {
        let sum = deltas
            .iter()
            .fold(T::default(), |sum, delta| sum.wrapping_add(*delta));
        last.wrapping_add(sum)
            .wrapping_add(min_delta.wrapping_mul_count(deltas.len()))
    }

    fn constant(&mut self, count: usize, min_delta: T, last: T) -> T {
        last.wrapping_add(min_delta.wrapping_mul_count(count))
    }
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
    let size = width.min(stored.len());
    // A group of 64-bit values takes at most 64 bytes.
    let mut padded = [0_u8; 64];
    padded[..size].copy_from_slice(&stored[..size]);
    let mut group = [T::default(); GROUP_VALUE_COUNT];
    T::unpack(&padded[..width], &mut group, bit_width);
    Ok(group)
}

/// Reads a header count, a ULEB128 varint of at most 32 bits, at `*position` of `input`.
fn read_header_count(input: &[u8], position: &mut usize) -> Result<u32, DeltaError> {
    u32::try_from(read_uleb128(input, position)?)
        .ok()
        .ok_or(DeltaError::HeaderOverflow)
}

/// Reads a zigzag-encoded ULEB128 varint at `*position` of `input`.
fn read_zigzag(input: &[u8], position: &mut usize) -> Result<i64, DeltaError> {
    let value = read_uleb128(input, position)?;
    Ok((value >> 1).cast_signed() ^ (value & 1).cast_signed().wrapping_neg())
}

/// Reads a ULEB128 varint of at most 64 bits at `*position` of `input`, and moves
/// `*position` past it.
fn read_uleb128(input: &[u8], position: &mut usize) -> Result<u64, DeltaError> {
    let mut value = 0_u64;
    for index in 0..VARINT_SIZE_MAX {
        let byte = *input
            .get(*position + index)
            .ok_or(DeltaError::UnexpectedEof)?;
        if index == VARINT_SIZE_MAX - 1 && byte > 1 {
            // The tenth byte holds bit 63 alone.
            return Err(DeltaError::HeaderOverflow);
        }
        value |= u64::from(byte & 0x7F) << (7 * index);
        if byte < 0x80 {
            *position += index + 1;
            return Ok(value);
        }
    }
    Err(DeltaError::HeaderOverflow)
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
trait DeltaInt: Copy + Default {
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
    fn wrapping_add(self, other: Self) -> Self;
    /// The value times `count`, wrapping.
    fn wrapping_mul_count(self, count: usize) -> Self;
    fn to_le(self) -> Self::Bytes;
    /// Unpacks `dst.len()` (a multiple of 8) values of `bit_width` bits from `src`.
    fn unpack(src: &[u8], dst: &mut [Self], bit_width: u8);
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

    fn wrapping_add(self, other: Self) -> Self {
        self.wrapping_add(other)
    }

    fn wrapping_mul_count(self, count: usize) -> Self {
        // Only the count's low 32 bits matter to a product that wraps at 32.
        self.wrapping_mul(Self::from_bits(count as u64))
    }

    fn to_le(self) -> Self::Bytes {
        self.to_le_bytes()
    }

    fn unpack(src: &[u8], dst: &mut [Self], bit_width: u8) {
        unpack_groups_u32(src, dst, bit_width);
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

    fn wrapping_add(self, other: Self) -> Self {
        self.wrapping_add(other)
    }

    fn wrapping_mul_count(self, count: usize) -> Self {
        self.wrapping_mul(count as Self)
    }

    fn to_le(self) -> Self::Bytes {
        self.to_le_bytes()
    }

    fn unpack(src: &[u8], dst: &mut [Self], bit_width: u8) {
        unpack_groups_u64(src, dst, bit_width);
    }
}

#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;
