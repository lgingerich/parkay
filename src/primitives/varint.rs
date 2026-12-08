//! Unsigned LEB128 varints and zigzag decoding: the one implementation behind the Thrift
//! compact protocol and Parquet's RLE/bit-packed hybrid and `DELTA_BINARY_PACKED`
//! headers.

/// Why a varint could not be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VarintError {
    /// The input ended inside the varint.
    UnexpectedEof,
    /// The varint has bits past its target's width, or more bytes than that width needs.
    Overflow,
}

/// An unsigned integer a LEB128 varint decodes into, with its zigzag-encoded signed
/// counterpart.
pub(crate) trait Uleb128: Copy {
    type Signed;
    const BITS: u32;

    fn from_u8(byte: u8) -> Self;
    fn shl_or(self, payload: u8, shift: u32) -> Self;

    /// Reverses zigzag encoding: `(n >> 1) ^ -(n & 1)`.
    fn zigzag_decode(self) -> Self::Signed;
}

macro_rules! impl_uleb128 {
    ($($unsigned:ty => $signed:ty),+ $(,)?) => {
        $(
            // The inline two-byte path in `read_uleb128` holds up to 14 bits.
            const _: () = assert!(<$unsigned>::BITS >= 14);

            impl Uleb128 for $unsigned {
                type Signed = $signed;
                const BITS: u32 = <$unsigned>::BITS;

                #[inline(always)]
                fn from_u8(byte: u8) -> Self {
                    Self::from(byte)
                }

                #[inline(always)]
                fn shl_or(self, payload: u8, shift: u32) -> Self {
                    self | (Self::from(payload) << shift)
                }

                #[inline(always)]
                fn zigzag_decode(self) -> $signed {
                    ((self >> 1) ^ (self & 1).wrapping_neg()).cast_signed()
                }
            }
        )+
    };
}

impl_uleb128!(u16 => i16, u32 => i32, u64 => i64);

/// Reads an unsigned LEB128 varint at `input[start..]` whose value must fit in `T::BITS`
/// bits, returning the value and its length in bytes (at most 10).
///
/// One- and two-byte varints, which hold nearly every RLE run header and most Thrift
/// values, are decoded inline; longer or truncated ones go to an out-of-line path.
/// Padded encodings (extra `0x80` continuation bytes) are accepted, as the reference
/// implementations do, as long as they stay within the byte limit for the width. Bits
/// beyond the width are rejected rather than discarded.
///
/// # Errors
///
/// Returns [`VarintError::UnexpectedEof`] if the input ends inside the varint, or
/// [`VarintError::Overflow`] if it does not fit in `T`.
#[inline]
pub(crate) fn read_uleb128<T: Uleb128>(input: &[u8], start: usize) -> Result<(T, u8), VarintError> {
    let Some(&first) = input.get(start) else {
        return Err(VarintError::UnexpectedEof);
    };
    if first < 0x80 {
        return Ok((T::from_u8(first), 1));
    }
    if let Some(&second) = input.get(start + 1)
        && second < 0x80
    {
        return Ok((T::from_u8(first & 0x7F).shl_or(second, 7), 2));
    }
    read_uleb128_slow(input, start)
}

/// The general path of [`read_uleb128`]: varints of three or more bytes, and errors.
#[cold]
#[inline(never)]
fn read_uleb128_slow<T: Uleb128>(input: &[u8], start: usize) -> Result<(T, u8), VarintError> {
    let mut value = T::from_u8(0);
    let mut length = 0_u8;
    let mut shift = 0_u32;
    // Bounded: `shift` grows by 7 per byte, and the loop ends once it reaches `T::BITS`.
    loop {
        if shift >= T::BITS {
            return Err(VarintError::Overflow);
        }
        let Some(&byte) = input.get(start + usize::from(length)) else {
            return Err(VarintError::UnexpectedEof);
        };
        length += 1;
        let payload = byte & 0x7F;
        let room = T::BITS - shift;
        if room < 7 && payload >> room != 0 {
            return Err(VarintError::Overflow);
        }
        value = value.shl_or(payload, shift);
        if byte < 0x80 {
            return Ok((value, length));
        }
        shift += 7;
    }
}

/// Where the varint starting at `start` in `input` ends: after its first byte, from
/// `start` onward, without a continuation bit. `None` if `input` ends first (or if
/// `start >= input.len()`).
#[inline(always)]
pub(crate) fn varint_end(input: &[u8], start: usize) -> Option<usize> {
    // Nearly all varints are 1–8 bytes and have at least 8 bytes remaining in the input,
    // so one SWAR word finds the terminator without a loop or data-dependent branch.
    let rest = input.get(start..)?;
    if let Some(&chunk) = rest.first_chunk::<8>() {
        let term = !u64::from_le_bytes(chunk) & 0x8080_8080_8080_8080;
        if term != 0 {
            return Some(start + (term.trailing_zeros() >> 3) as usize + 1);
        }
    }
    varint_end_slow(input, start)
}

/// Tail / >8-byte varint slow path for [`varint_end`].
#[cold]
#[inline(never)]
fn varint_end_slow(input: &[u8], start: usize) -> Option<usize> {
    let last = input.get(start..)?.iter().position(|&byte| byte < 0x80)?;
    Some(start + last + 1)
}

/// Test-only encoders for building varint streams.
#[cfg(test)]
pub(crate) mod test_support {
    /// Appends `value` as an unsigned LEB128 varint.
    pub(crate) fn write_uleb128(out: &mut Vec<u8>, mut value: u64) {
        while value >= 0x80 {
            out.push(u8::try_from(value & 0x7F).unwrap() | 0x80);
            value >>= 7;
        }
        out.push(u8::try_from(value).unwrap());
    }

    /// Appends `value` zigzag-encoded as an unsigned LEB128 varint.
    pub(crate) fn write_zigzag(out: &mut Vec<u8>, value: i64) {
        write_uleb128(
            out,
            (value << 1).cast_unsigned() ^ (value >> 63).cast_unsigned(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{write_uleb128, write_zigzag};
    use super::{Uleb128, VarintError, read_uleb128, varint_end};
    use proptest::prelude::*;

    #[test]
    fn reads_every_length_at_an_offset() {
        let cases: &[(&[u8], u64, u8)] = &[
            (&[0x00], 0, 1),
            (&[0x7F], 127, 1),
            (&[0x80, 0x01], 128, 2),
            (&[0xFF, 0x7F], 16_383, 2),
            (&[0x80, 0x80, 0x01], 16_384, 3),
            (&[0xFF, 0xFF, 0xFF, 0xFF, 0x0F], u64::from(u32::MAX), 5),
            (&[0x80, 0x80, 0x00], 0, 3),
        ];
        for &(bytes, value, length) in cases {
            let mut input = vec![0xAA];
            input.extend_from_slice(bytes);
            input.push(0xFF);
            assert_eq!(
                read_uleb128::<u64>(&input, 1),
                Ok((value, length)),
                "{bytes:?}"
            );
        }
    }

    #[test]
    fn rejects_bits_and_bytes_past_the_width() {
        // u16: the third byte holds bits 14..16 only.
        assert_eq!(
            read_uleb128::<u16>(&[0xFF, 0xFF, 0x03], 0),
            Ok((u16::MAX, 3))
        );
        assert_eq!(
            read_uleb128::<u16>(&[0xFF, 0xFF, 0x04], 0),
            Err(VarintError::Overflow)
        );
        assert_eq!(
            read_uleb128::<u16>(&[0x80, 0x80, 0x80, 0x00], 0),
            Err(VarintError::Overflow)
        );
        // u32: the fifth byte holds bits 28..32 only.
        assert_eq!(
            read_uleb128::<u32>(&[0x80, 0x80, 0x80, 0x80, 0x10], 0),
            Err(VarintError::Overflow)
        );
        assert_eq!(
            read_uleb128::<u32>(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x00], 0),
            Err(VarintError::Overflow)
        );
        // u64: the tenth byte holds bit 63 only.
        let mut max = vec![0xFF; 9];
        max.push(0x01);
        assert_eq!(read_uleb128::<u64>(&max, 0), Ok((u64::MAX, 10)));
        max[9] = 0x02;
        assert_eq!(read_uleb128::<u64>(&max, 0), Err(VarintError::Overflow));
        assert_eq!(
            read_uleb128::<u64>(&[0x80; 11], 0),
            Err(VarintError::Overflow)
        );
    }

    #[test]
    fn reports_truncation() {
        assert_eq!(read_uleb128::<u32>(&[], 0), Err(VarintError::UnexpectedEof));
        assert_eq!(
            read_uleb128::<u32>(&[0x01], 1),
            Err(VarintError::UnexpectedEof)
        );
        assert_eq!(
            read_uleb128::<u32>(&[0x80], 0),
            Err(VarintError::UnexpectedEof)
        );
        assert_eq!(
            read_uleb128::<u32>(&[0x80, 0x80], 0),
            Err(VarintError::UnexpectedEof)
        );
        // Overflow is found before the input runs out.
        assert_eq!(
            read_uleb128::<u32>(&[0x80, 0x80, 0x80, 0x80, 0x80], 0),
            Err(VarintError::Overflow)
        );
    }

    #[test]
    fn zigzag_decodes_extremes() {
        assert_eq!(0_u32.zigzag_decode(), 0);
        assert_eq!(1_u32.zigzag_decode(), -1);
        assert_eq!(2_u32.zigzag_decode(), 1);
        assert_eq!(u16::MAX.zigzag_decode(), i16::MIN);
        assert_eq!(u32::MAX.zigzag_decode(), i32::MIN);
        assert_eq!((u64::MAX - 1).zigzag_decode(), i64::MAX);
    }

    #[test]
    fn varint_end_finds_terminator_in_swar_and_slow_paths() {
        // Every length 1..=10, both with trailing padding (SWAR path for <=8) and tight
        // (slow path for <8 bytes remaining or >8-byte varint), at offset 0 and offset 3.
        for len in 1_usize..=10 {
            let mut tight = vec![0xAA; 3];
            tight.extend(std::iter::repeat_n(0x81, len - 1));
            tight.push(0x01);
            assert_eq!(varint_end(&tight[3..], 0), Some(len), "tight len={len}");
            assert_eq!(varint_end(&tight, 3), Some(3 + len), "offset len={len}");

            let mut padded = tight.clone();
            padded.extend_from_slice(&[0xFF; 16]);
            assert_eq!(varint_end(&padded[3..], 0), Some(len), "padded len={len}");
            assert_eq!(
                varint_end(&padded, 3),
                Some(3 + len),
                "padded offset len={len}"
            );
        }

        // Truncated, empty, and out-of-range starts return `None`.
        assert_eq!(varint_end(&[], 0), None);
        assert_eq!(varint_end(&[0x01], 1), None);
        assert_eq!(varint_end(&[0x01], 5), None);
        assert_eq!(varint_end(&[0x80], 0), None);
        assert_eq!(varint_end(&[0x80; 7], 0), None);
        assert_eq!(varint_end(&[0x80; 8], 0), None);
        assert_eq!(varint_end(&[0x80; 12], 0), None);
        assert_eq!(varint_end(&[0x00, 0x80, 0x80], 1), None);
    }

    proptest! {
        #[test]
        fn round_trips_every_width(value: u64, signed: i64) {
            let mut bytes = Vec::new();
            write_uleb128(&mut bytes, value);
            let length = u8::try_from(bytes.len()).unwrap();
            prop_assert_eq!(read_uleb128::<u64>(&bytes, 0), Ok((value, length)));
            // A minimal encoding too wide for the target overflows; it never runs out.
            let as_u32 = u32::try_from(value).ok().map(|v| (v, length)).ok_or(VarintError::Overflow);
            prop_assert_eq!(read_uleb128::<u32>(&bytes, 0), as_u32);
            let as_u16 = u16::try_from(value).ok().map(|v| (v, length)).ok_or(VarintError::Overflow);
            prop_assert_eq!(read_uleb128::<u16>(&bytes, 0), as_u16);

            let mut zigzag = Vec::new();
            write_zigzag(&mut zigzag, signed);
            let (raw, _) = read_uleb128::<u64>(&zigzag, 0).unwrap();
            prop_assert_eq!(raw.zigzag_decode(), signed);
        }
    }
}
