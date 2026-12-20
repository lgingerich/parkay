//! Zero-copy, leaf-slot-aligned batch inputs for [`super::ColumnWriter`].

use crate::convert::{
    i128_to_be_fixed_bytes, i128_to_be_minimal_bytes, i256_to_be_fixed_bytes,
    i256_to_be_minimal_bytes,
};
use crate::errors::WriteError;
use crate::types::PhysicalType;

/// Borrowed LSB-first bitmap slice with an arbitrary starting bit offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitSlice<'a> {
    bytes: &'a [u8],
    bit_offset: usize,
    len: usize,
}

impl<'a> BitSlice<'a> {
    /// Creates a validated [`BitSlice`] covering `len` bits starting at `bit_offset` in
    /// `bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::InputLengthMismatch`] if `bytes` does not hold at least
    /// `(bit_offset + len).div_ceil(8)` bytes.
    pub fn new(bytes: &'a [u8], bit_offset: usize, len: usize) -> Result<Self, WriteError> {
        let end_bits = bit_offset
            .checked_add(len)
            .ok_or(WriteError::InputLengthMismatch {
                expected: usize::MAX,
                found: bytes.len(),
            })?;
        let needed_bytes = end_bits.div_ceil(8);
        if bytes.len() < needed_bytes {
            return Err(WriteError::InputLengthMismatch {
                expected: needed_bytes,
                found: bytes.len(),
            });
        }
        Ok(Self {
            bytes,
            bit_offset,
            len,
        })
    }

    /// Underlying byte slice.
    #[must_use]
    #[inline]
    pub const fn bytes(self) -> &'a [u8] {
        self.bytes
    }

    /// Starting bit offset inside [`Self::bytes`].
    #[must_use]
    #[inline]
    pub const fn bit_offset(self) -> usize {
        self.bit_offset
    }

    /// Number of bits covered by this slice.
    #[must_use]
    #[inline]
    pub const fn len(self) -> usize {
        self.len
    }

    /// Whether this slice covers zero bits.
    #[must_use]
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Returns whether bit `index` (`0 <= index < self.len()`) is set (`1`).
    #[must_use]
    #[inline]
    pub fn is_set(self, index: usize) -> bool {
        debug_assert!(index < self.len);
        let bit = self.bit_offset + index;
        ((self.bytes[bit >> 3] >> (bit & 7)) & 1) != 0
    }

    /// Counts how many bits in `self` are set (`1`).
    #[must_use]
    pub fn count_ones(self) -> usize {
        if self.len == 0 {
            return 0;
        }
        let mut ones = 0_usize;
        let mut bit = self.bit_offset;
        let mut rem = self.len;
        // Head unaligned bits.
        let head = bit & 7;
        if head != 0 {
            let take = rem.min(8 - head);
            let mask = ((1_u16 << take) - 1) as u8;
            ones += ((self.bytes[bit >> 3] >> head) & mask).count_ones() as usize;
            bit += take;
            rem -= take;
        }
        // Full bytes.
        let byte_start = bit >> 3;
        let full_bytes = rem >> 3;
        for &b in &self.bytes[byte_start..byte_start + full_bytes] {
            ones += b.count_ones() as usize;
        }
        // Tail bits.
        let tail = rem & 7;
        if tail != 0 {
            let mask = (1_u8 << tail) - 1;
            ones += (self.bytes[byte_start + full_bytes] & mask).count_ones() as usize;
        }
        ones
    }
}

/// Nullability bitmap for a flat nullable column or a dictionary's values array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidityInput<'a> {
    /// Every slot is non-null.
    AllValid,
    /// Every slot is null.
    AllNull,
    /// Explicit LSB-first validity bitmap (`1` = valid, `0` = null).
    Bitmap(BitSlice<'a>),
}

impl ValidityInput<'_> {
    /// Returns whether slot `index` is valid (`true`) or null (`false`).
    #[inline]
    pub(crate) fn is_valid(self, index: usize) -> bool {
        match self {
            Self::AllValid => true,
            Self::AllNull => false,
            Self::Bitmap(bits) => bits.is_set(index),
        }
    }
}

/// Width and signedness of a narrow integer input widened on the fly to Parquet `INT32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NarrowIntInput {
    /// Signed 8-bit integer (`i8`, sign-extended to `i32`).
    I8,
    /// Unsigned 8-bit integer (`u8`, zero-extended to `i32`).
    U8,
    /// Signed 16-bit integer (`i16`, sign-extended to `i32`).
    I16,
    /// Unsigned 16-bit integer (`u16`, zero-extended to `i32`).
    U16,
}

impl NarrowIntInput {
    /// Byte width of one input slot (`1` or `2`).
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
        }
    }

    /// Reads slot `index` from `values` and widens it to an `i32`.
    #[inline]
    pub(crate) fn read_i32(self, values: &[u8], index: usize) -> i32 {
        match self {
            Self::I8 => i32::from(values[index].cast_signed()),
            Self::U8 => i32::from(values[index]),
            Self::I16 => {
                let off = index * 2;
                i32::from(i16::from_le_bytes([values[off], values[off + 1]]))
            }
            Self::U16 => {
                let off = index * 2;
                i32::from(u16::from_le_bytes([values[off], values[off + 1]]))
            }
        }
    }
}

/// Fixed-width little-endian signed integer width of an input decimal buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecimalInputWidth {
    /// 4-byte LE `i32` (`Decimal32`).
    Decimal32,
    /// 8-byte LE `i64` (`Decimal64`).
    Decimal64,
    /// 16-byte LE `i128` (`Decimal128`).
    Decimal128,
    /// 32-byte LE signed 256-bit integer (`Decimal256`).
    Decimal256,
}

impl DecimalInputWidth {
    /// Byte width of one input slot (`4`, `8`, `16`, or `32`).
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Decimal32 => 4,
            Self::Decimal64 => 8,
            Self::Decimal128 => 16,
            Self::Decimal256 => 32,
        }
    }
}

/// Integer width and signedness of pre-dictionary input keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DictionaryKeyWidth {
    /// Signed 8-bit key (`i8`).
    I8,
    /// Unsigned 8-bit key (`u8`).
    U8,
    /// Signed 16-bit key (`i16`).
    I16,
    /// Unsigned 16-bit key (`u16`).
    U16,
    /// Signed 32-bit key (`i32`).
    I32,
    /// Unsigned 32-bit key (`u32`).
    U32,
    /// Signed 64-bit key (`i64`).
    I64,
    /// Unsigned 64-bit key (`u64`).
    U64,
}

impl DictionaryKeyWidth {
    /// Byte width of one key slot.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 => 4,
            Self::I64 | Self::U64 => 8,
        }
    }

    /// Reads key at `slot` and validates `0 <= key < dict_len`.
    #[inline]
    pub(crate) fn read_validated_key(
        self,
        keys: &[u8],
        slot: usize,
        dict_len: u32,
    ) -> Result<u32, WriteError> {
        let raw_i64: i64 = match self {
            Self::I8 => i64::from(keys[slot].cast_signed()),
            Self::U8 => i64::from(keys[slot]),
            Self::I16 => {
                let o = slot * 2;
                i64::from(i16::from_le_bytes([keys[o], keys[o + 1]]))
            }
            Self::U16 => {
                let o = slot * 2;
                i64::from(u16::from_le_bytes([keys[o], keys[o + 1]]))
            }
            Self::I32 => {
                let o = slot * 4;
                i64::from(i32::from_le_bytes(
                    keys[o..o + 4].try_into().unwrap_or([0; 4]),
                ))
            }
            Self::U32 => {
                let o = slot * 4;
                i64::from(u32::from_le_bytes(
                    keys[o..o + 4].try_into().unwrap_or([0; 4]),
                ))
            }
            Self::I64 => {
                let o = slot * 8;
                i64::from_le_bytes(keys[o..o + 8].try_into().unwrap_or([0; 8]))
            }
            Self::U64 => {
                let o = slot * 8;
                let v = u64::from_le_bytes(keys[o..o + 8].try_into().unwrap_or([0; 8]));
                if v < u64::from(dict_len) {
                    return Ok(v as u32);
                }
                return Err(WriteError::DictionaryIndexOutOfRange {
                    key: i64::try_from(v).unwrap_or(i64::MAX),
                    dictionary_len: dict_len,
                });
            }
        };
        if raw_i64 < 0 || raw_i64 >= i64::from(dict_len) {
            return Err(WriteError::DictionaryIndexOutOfRange {
                key: raw_i64,
                dictionary_len: dict_len,
            });
        }
        Ok(raw_i64.cast_unsigned() as u32)
    }
}

/// Pre-dictionary values array passed with [`ValuesInput::Dictionary`].
#[derive(Debug, Clone, Copy)]
pub struct DictionaryValuesInput<'a> {
    values: &'a ValuesInput<'a>,
    validity: ValidityInput<'a>,
    len: u32,
    identity: Option<u64>,
}

impl<'a> DictionaryValuesInput<'a> {
    /// Creates a new dictionary values descriptor.
    #[must_use]
    pub const fn new(values: &'a ValuesInput<'a>, validity: ValidityInput<'a>, len: u32) -> Self {
        Self {
            values,
            validity,
            len,
            identity: None,
        }
    }

    /// Attaches an optional stable identity (such as a buffer pointer) so consecutive
    /// batches sharing the same dictionary can reuse their code-remap table.
    #[must_use]
    pub const fn with_identity(mut self, identity: u64) -> Self {
        self.identity = Some(identity);
        self
    }

    /// Underlying non-dictionary values layout.
    #[must_use]
    pub const fn values(&self) -> &'a ValuesInput<'a> {
        self.values
    }

    /// Validity of the dictionary's own entries (Arrow allows nulls inside
    /// `DictionaryArray::values()`).
    #[must_use]
    pub const fn validity(&self) -> ValidityInput<'a> {
        self.validity
    }

    /// Number of entries in the dictionary.
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.len
    }

    /// Whether the dictionary has zero entries.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Optional dictionary identity token for cross-batch remap caching.
    #[must_use]
    pub const fn identity(&self) -> Option<u64> {
        self.identity
    }
}

/// Physical input layout for a batch of leaf slots (`slot_count == count(def >= D_R)`).
#[derive(Debug, Clone, Copy)]
pub enum ValuesInput<'a> {
    /// Zero-buffer sentinel for all-null batches (`def < def_max` at every slot).
    AllNull,
    /// Fixed-width little-endian values already in the column's physical byte width
    /// (`INT32`, `INT64`, `INT96`, `FLOAT`, `DOUBLE`, `FIXED_LEN_BYTE_ARRAY`).
    Fixed {
        /// Raw little-endian bytes (`slot_count * value_size` bytes).
        values: &'a [u8],
        /// Byte width per slot (`4`, `8`, `12`, or `type_length`).
        value_size: u32,
    },
    /// Narrow integers widened to Parquet `INT32` on the fly.
    NarrowInt {
        /// Raw little-endian narrow integer bytes.
        values: &'a [u8],
        /// Narrow integer width and signedness.
        width: NarrowIntInput,
    },
    /// Little-endian signed decimal slots converted to `INT32`, `INT64`, big-endian
    /// `FIXED_LEN_BYTE_ARRAY(type_length)`, or minimal big-endian `BYTE_ARRAY`.
    Decimal {
        /// Raw little-endian decimal slot bytes.
        values: &'a [u8],
        /// Input decimal slot width.
        input_width: DecimalInputWidth,
    },
    /// Packed LSB-first booleans (`PhysicalType::Boolean`).
    Bitmap(BitSlice<'a>),
    /// Variable-length byte arrays with 32-bit little-endian signed offsets
    /// (`(slot_count + 1) * 4` bytes; `offsets[0]` may be `> 0` for sliced arrays).
    ByteArray32 {
        /// Backing byte buffer.
        values: &'a [u8],
        /// Raw LE `i32` offsets (`(slot_count + 1) * 4` bytes).
        offsets: &'a [u8],
    },
    /// Variable-length byte arrays with 64-bit little-endian signed offsets
    /// (`(slot_count + 1) * 8` bytes; `offsets[0]` may be `> 0`).
    ByteArray64 {
        /// Backing byte buffer.
        values: &'a [u8],
        /// Raw LE `i64` offsets (`(slot_count + 1) * 8` bytes).
        offsets: &'a [u8],
    },
    /// 16-byte German byte views (`Utf8View` / `BinaryView`).
    ByteView {
        /// Raw 16-byte view structs (`slot_count * 16` bytes).
        views: &'a [u8],
        /// Out-of-line data buffers referenced by views with `len > 12`.
        buffers: &'a [&'a [u8]],
    },
    /// Pre-dictionary input (Arrow `DictionaryArray` or constant-encoded vector).
    Dictionary {
        /// Raw LE key buffer (`slot_count * key_width.byte_size()` bytes).
        keys: &'a [u8],
        /// Key integer width and signedness.
        key_width: DictionaryKeyWidth,
        /// Dictionary values descriptor.
        dictionary: DictionaryValuesInput<'a>,
    },
}

/// One batch of rows for a single leaf column.
#[derive(Debug, Clone, Copy)]
pub struct ColumnInput<'a> {
    values: ValuesInput<'a>,
    validity: Option<ValidityInput<'a>>,
    definition_levels: Option<&'a [u8]>,
    repetition_levels: Option<&'a [u8]>,
    row_count: u32,
}

impl<'a> ColumnInput<'a> {
    /// Creates a batch for a flat `REQUIRED` column (`def_max == 0`, `rep_max == 0`).
    #[must_use]
    pub const fn required(values: ValuesInput<'a>, row_count: u32) -> Self {
        Self {
            values,
            validity: None,
            definition_levels: None,
            repetition_levels: None,
            row_count,
        }
    }

    /// Creates a batch for a flat `OPTIONAL` column (`def_max == 1`, `rep_max == 0`).
    #[must_use]
    pub const fn nullable(
        values: ValuesInput<'a>,
        validity: ValidityInput<'a>,
        row_count: u32,
    ) -> Self {
        Self {
            values,
            validity: Some(validity),
            definition_levels: None,
            repetition_levels: None,
            row_count,
        }
    }

    /// Creates a batch for a nested or repeated column with explicit Dremel levels.
    #[must_use]
    pub const fn nested(
        values: ValuesInput<'a>,
        definition_levels: &'a [u8],
        repetition_levels: Option<&'a [u8]>,
        row_count: u32,
    ) -> Self {
        Self {
            values,
            validity: None,
            definition_levels: Some(definition_levels),
            repetition_levels,
            row_count,
        }
    }

    /// Values layout for this batch.
    #[must_use]
    pub const fn values(&self) -> ValuesInput<'a> {
        self.values
    }

    /// Validity specification for flat nullable batches.
    #[must_use]
    pub const fn validity(&self) -> Option<ValidityInput<'a>> {
        self.validity
    }

    /// Explicit definition levels for nested batches.
    #[must_use]
    pub const fn definition_levels(&self) -> Option<&'a [u8]> {
        self.definition_levels
    }

    /// Explicit repetition levels for repeated batches.
    #[must_use]
    pub const fn repetition_levels(&self) -> Option<&'a [u8]> {
        self.repetition_levels
    }

    /// Number of top-level rows in this batch.
    #[must_use]
    pub const fn row_count(&self) -> u32 {
        self.row_count
    }
}

fn check_exact_byte_len(found: usize, count: usize, elem_size: usize) -> Result<(), WriteError> {
    let expected = count
        .checked_mul(elem_size)
        .ok_or(WriteError::InputLengthMismatch {
            expected: usize::MAX,
            found,
        })?;
    if found != expected {
        return Err(WriteError::InputLengthMismatch { expected, found });
    }
    Ok(())
}

fn check_offsets_byte_len(
    found: usize,
    slot_count: usize,
    offset_size: usize,
) -> Result<(), WriteError> {
    let expected = slot_count
        .checked_add(1)
        .and_then(|n| n.checked_mul(offset_size))
        .ok_or(WriteError::InputLengthMismatch {
            expected: usize::MAX,
            found,
        })?;
    if found != expected {
        return Err(WriteError::InputLengthMismatch { expected, found });
    }
    Ok(())
}

fn validate_fixed_layout(
    bytes: &[u8],
    value_size: u32,
    physical_type: PhysicalType,
    type_length: Option<u32>,
    slot_count: usize,
) -> Result<(), WriteError> {
    let expected_size = match physical_type {
        PhysicalType::Int32 | PhysicalType::Float => 4,
        PhysicalType::Int64 | PhysicalType::Double => 8,
        PhysicalType::Int96 => 12,
        PhysicalType::FixedLenByteArray => type_length.unwrap_or(0),
        PhysicalType::Boolean | PhysicalType::ByteArray => {
            return Err(WriteError::InputTypeMismatch {
                expected: physical_type,
                detail: "Fixed input is not valid for BOOLEAN or BYTE_ARRAY",
            });
        }
    };
    if value_size != expected_size {
        return Err(WriteError::InputTypeMismatch {
            expected: physical_type,
            detail: "Fixed value_size does not match column physical byte width",
        });
    }
    check_exact_byte_len(bytes.len(), slot_count, value_size as usize)
}

fn validate_dictionary_layout(
    keys: &[u8],
    key_width: DictionaryKeyWidth,
    dictionary: DictionaryValuesInput<'_>,
    physical_type: PhysicalType,
    type_length: Option<u32>,
    slot_count: usize,
) -> Result<(), WriteError> {
    if matches!(dictionary.values(), ValuesInput::Dictionary { .. }) {
        return Err(WriteError::InputTypeMismatch {
            expected: physical_type,
            detail: "nested Dictionary values inside Dictionary are not allowed",
        });
    }
    check_exact_byte_len(keys.len(), slot_count, key_width.byte_size())?;
    if let ValidityInput::Bitmap(bits) = dictionary.validity()
        && bits.len() != dictionary.len() as usize
    {
        return Err(WriteError::InputLengthMismatch {
            expected: dictionary.len() as usize,
            found: bits.len(),
        });
    }
    validate_values_layout(
        *dictionary.values(),
        physical_type,
        type_length,
        dictionary.len() as usize,
    )
}

/// Validates that `values` matches `physical_type` / `type_length` and holds enough buffer
/// bytes for `slot_count` leaf slots.
pub(crate) fn validate_values_layout(
    values: ValuesInput<'_>,
    physical_type: PhysicalType,
    type_length: Option<u32>,
    slot_count: usize,
) -> Result<(), WriteError> {
    match values {
        ValuesInput::AllNull => Ok(()),
        ValuesInput::Fixed {
            values: bytes,
            value_size,
        } => validate_fixed_layout(bytes, value_size, physical_type, type_length, slot_count),
        ValuesInput::NarrowInt {
            values: bytes,
            width,
        } => {
            if physical_type != PhysicalType::Int32 {
                return Err(WriteError::InputTypeMismatch {
                    expected: physical_type,
                    detail: "NarrowInt input is only valid for INT32 columns",
                });
            }
            check_exact_byte_len(bytes.len(), slot_count, width.byte_size())
        }
        ValuesInput::Decimal {
            values: bytes,
            input_width,
        } => {
            let compatible = matches!(
                (input_width, physical_type),
                (DecimalInputWidth::Decimal32, PhysicalType::Int32)
                    | (DecimalInputWidth::Decimal64, PhysicalType::Int64)
                    | (
                        DecimalInputWidth::Decimal128 | DecimalInputWidth::Decimal256,
                        PhysicalType::FixedLenByteArray | PhysicalType::ByteArray,
                    )
            );
            if !compatible {
                return Err(WriteError::InputTypeMismatch {
                    expected: physical_type,
                    detail: "Decimal input width is incompatible with column physical type",
                });
            }
            check_exact_byte_len(bytes.len(), slot_count, input_width.byte_size())
        }
        ValuesInput::Bitmap(bits) => {
            if physical_type != PhysicalType::Boolean {
                return Err(WriteError::InputTypeMismatch {
                    expected: physical_type,
                    detail: "Bitmap input is only valid for BOOLEAN columns",
                });
            }
            if bits.len() != slot_count {
                return Err(WriteError::InputLengthMismatch {
                    expected: slot_count,
                    found: bits.len(),
                });
            }
            Ok(())
        }
        ValuesInput::ByteArray32 { offsets, .. } => {
            if physical_type != PhysicalType::ByteArray {
                return Err(WriteError::InputTypeMismatch {
                    expected: physical_type,
                    detail: "ByteArray32 input is only valid for BYTE_ARRAY columns",
                });
            }
            check_offsets_byte_len(offsets.len(), slot_count, 4)
        }
        ValuesInput::ByteArray64 { offsets, .. } => {
            if physical_type != PhysicalType::ByteArray {
                return Err(WriteError::InputTypeMismatch {
                    expected: physical_type,
                    detail: "ByteArray64 input is only valid for BYTE_ARRAY columns",
                });
            }
            check_offsets_byte_len(offsets.len(), slot_count, 8)
        }
        ValuesInput::ByteView { views, .. } => {
            if physical_type != PhysicalType::ByteArray {
                return Err(WriteError::InputTypeMismatch {
                    expected: physical_type,
                    detail: "ByteView input is only valid for BYTE_ARRAY columns",
                });
            }
            check_exact_byte_len(views.len(), slot_count, 16)
        }
        ValuesInput::Dictionary {
            keys,
            key_width,
            dictionary,
        } => validate_dictionary_layout(
            keys,
            key_width,
            dictionary,
            physical_type,
            type_length,
            slot_count,
        ),
    }
}

/// Resolves one `ByteArray32` slot with full offset monotonicity, bounds, and `i32::MAX`
/// length checks.
#[inline]
pub(crate) fn byte_array32_slot<'a>(
    values: &'a [u8],
    offsets: &[u8],
    slot: usize,
) -> Result<&'a [u8], WriteError> {
    let o0 = slot * 4;
    let start_i32 = i32::from_le_bytes(offsets[o0..o0 + 4].try_into().unwrap_or([0; 4]));
    let end_i32 = i32::from_le_bytes(offsets[o0 + 4..o0 + 8].try_into().unwrap_or([0; 4]));
    if start_i32 < 0 || end_i32 < start_i32 {
        return Err(WriteError::InvalidOffsets {
            detail: "32-bit offset is negative or non-monotonic",
        });
    }
    let start = start_i32.cast_unsigned() as usize;
    let end = end_i32.cast_unsigned() as usize;
    values.get(start..end).ok_or(WriteError::InvalidOffsets {
        detail: "32-bit offset range exceeds values buffer",
    })
}

/// Resolves one `ByteArray64` slot with full offset monotonicity, bounds, and `i32::MAX`
/// item-length checks.
#[inline]
pub(crate) fn byte_array64_slot<'a>(
    values: &'a [u8],
    offsets: &[u8],
    slot: usize,
) -> Result<&'a [u8], WriteError> {
    let o0 = slot * 8;
    let start_i64 = i64::from_le_bytes(offsets[o0..o0 + 8].try_into().unwrap_or([0; 8]));
    let end_i64 = i64::from_le_bytes(offsets[o0 + 8..o0 + 16].try_into().unwrap_or([0; 8]));
    if start_i64 < 0 || end_i64 < start_i64 {
        return Err(WriteError::InvalidOffsets {
            detail: "64-bit offset is negative or non-monotonic",
        });
    }
    let item_len = end_i64 - start_i64;
    if item_len > i64::from(i32::MAX) {
        return Err(WriteError::InvalidOffsets {
            detail: "byte array item length exceeds i32::MAX",
        });
    }
    let Ok(start) = usize::try_from(start_i64) else {
        return Err(WriteError::InvalidOffsets {
            detail: "64-bit offset exceeds addressable range",
        });
    };
    let Ok(end) = usize::try_from(end_i64) else {
        return Err(WriteError::InvalidOffsets {
            detail: "64-bit offset exceeds addressable range",
        });
    };
    values.get(start..end).ok_or(WriteError::InvalidOffsets {
        detail: "64-bit offset range exceeds values buffer",
    })
}

/// Resolves one 16-byte German `ByteView` slot with full untrusted-input validation.
#[inline]
pub(crate) fn byte_view_slot<'a>(
    views: &'a [u8],
    buffers: &'a [&'a [u8]],
    slot: usize,
) -> Result<&'a [u8], WriteError> {
    let base = slot * 16;
    let view = &views[base..base + 16];
    let len_i32 = i32::from_le_bytes(view[0..4].try_into().unwrap_or([0; 4]));
    if len_i32 < 0 {
        return Err(WriteError::InvalidView {
            detail: "view length is negative or exceeds i32::MAX",
        });
    }
    let len = len_i32.cast_unsigned() as usize;
    if len <= 12 {
        return Ok(&view[4..4 + len]);
    }
    let buf_idx = u32::from_le_bytes(view[8..12].try_into().unwrap_or([0; 4])) as usize;
    let offset = u32::from_le_bytes(view[12..16].try_into().unwrap_or([0; 4])) as usize;
    let Some(buf) = buffers.get(buf_idx) else {
        return Err(WriteError::InvalidView {
            detail: "view buffer index out of bounds",
        });
    };
    let Some(end) = offset.checked_add(len) else {
        return Err(WriteError::InvalidView {
            detail: "view offset + length overflow",
        });
    };
    let Some(slice) = buf.get(offset..end) else {
        return Err(WriteError::InvalidView {
            detail: "view byte range exceeds buffer length",
        });
    };
    if slice[..4] != view[4..8] {
        return Err(WriteError::InvalidView {
            detail: "view inline prefix does not match buffer bytes",
        });
    }
    Ok(slice)
}

/// Validates UTF-8 on `bytes` using `simdutf8` when `validate_utf8` is enabled.
#[inline]
pub(crate) fn check_utf8(bytes: &[u8], slot: usize, validate_utf8: bool) -> Result<(), WriteError> {
    if validate_utf8 && simdutf8::basic::from_utf8(bytes).is_err() {
        return Err(WriteError::InvalidUtf8 { slot });
    }
    Ok(())
}

/// Encodes one `Decimal128` or `Decimal256` slot into a big-endian byte slice inside
/// `scratch` (`[u8; 32]`), returning the slice to write (`type_length` bytes for `FLBA`,
/// or minimal `>= 1` B big-endian for `BYTE_ARRAY`).
#[inline]
pub(crate) fn decimal_slot_to_be<'s>(
    values: &[u8],
    input_width: DecimalInputWidth,
    physical_type: PhysicalType,
    type_length: Option<u32>,
    slot: usize,
    scratch: &'s mut [u8; 32],
) -> Result<&'s [u8], WriteError> {
    match (input_width, physical_type) {
        (DecimalInputWidth::Decimal128, PhysicalType::FixedLenByteArray) => {
            let target = type_length.unwrap_or(0) as usize;
            let o = slot * 16;
            let raw: [u8; 16] = values[o..o + 16].try_into().unwrap_or([0; 16]);
            let val = i128::from_le_bytes(raw);
            if target > 32 {
                // Target wider than 32 B is rare; handled via sign-extended caller path if needed.
                return Err(WriteError::DecimalOutOfRange {
                    slot,
                    target_bytes: target as u32,
                });
            }
            if !i128_to_be_fixed_bytes(val, &mut scratch[..target]) {
                return Err(WriteError::DecimalOutOfRange {
                    slot,
                    target_bytes: target as u32,
                });
            }
            Ok(&scratch[..target])
        }
        (DecimalInputWidth::Decimal128, PhysicalType::ByteArray) => {
            let o = slot * 16;
            let raw: [u8; 16] = values[o..o + 16].try_into().unwrap_or([0; 16]);
            let val = i128::from_le_bytes(raw);
            let len = i128_to_be_minimal_bytes(val, scratch);
            Ok(&scratch[..len])
        }
        (DecimalInputWidth::Decimal256, PhysicalType::FixedLenByteArray) => {
            let target = type_length.unwrap_or(0) as usize;
            let o = slot * 32;
            let raw: [u8; 32] = values[o..o + 32].try_into().unwrap_or([0; 32]);
            if target > 32 {
                return Err(WriteError::DecimalOutOfRange {
                    slot,
                    target_bytes: target as u32,
                });
            }
            if !i256_to_be_fixed_bytes(&raw, &mut scratch[..target]) {
                return Err(WriteError::DecimalOutOfRange {
                    slot,
                    target_bytes: target as u32,
                });
            }
            Ok(&scratch[..target])
        }
        (DecimalInputWidth::Decimal256, PhysicalType::ByteArray) => {
            let o = slot * 32;
            let raw: [u8; 32] = values[o..o + 32].try_into().unwrap_or([0; 32]);
            let len = i256_to_be_minimal_bytes(&raw, scratch);
            Ok(&scratch[..len])
        }
        _ => Err(WriteError::InputTypeMismatch {
            expected: physical_type,
            detail: "decimal_slot_to_be called on non-byte decimal column",
        }),
    }
}
