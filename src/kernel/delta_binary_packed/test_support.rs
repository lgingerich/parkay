//! Test support shared by the crate's unit tests: an encoder of `DELTA_BINARY_PACKED`
//! streams, written from the format's description independently of the decoder.
//!
//! It writes whatever stream it is given, so tests can build what real writers rarely do
//! but the format allows: wider bit widths than the deltas need, any block shape, padding
//! of any bits, and arbitrary bit widths for miniblocks that hold no values. It can also
//! end the last miniblock at the byte holding its last value, as a writer that does not
//! pad would. On it are built the values sections of the two encodings whose lengths are
//! such streams, `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY`.

use super::DeltaValueType;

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
                let packed = pack(&miniblock.residuals, miniblock.bit_width);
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

/// `values` packed LSB-first at `bit_width` bits each, bit by bit.
fn pack(values: &[u64], bit_width: u8) -> Vec<u8> {
    let width = usize::from(bit_width);
    let mut out = vec![0_u8; (values.len() * width).div_ceil(8)];
    let mut bit_position = 0;
    for &value in values {
        for bit in 0..width {
            if (value >> bit) & 1 == 1 {
                out[bit_position / 8] |= 1 << (bit_position % 8);
            }
            bit_position += 1;
        }
    }
    out
}

pub(crate) fn write_uleb128(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(u8::try_from(value & 0x7F).unwrap() | 0x80);
        value >>= 7;
    }
    out.push(u8::try_from(value).unwrap());
}

pub(crate) fn write_zigzag(out: &mut Vec<u8>, value: i64) {
    write_uleb128(
        out,
        (value << 1).cast_unsigned() ^ (value >> 63).cast_unsigned(),
    );
}
