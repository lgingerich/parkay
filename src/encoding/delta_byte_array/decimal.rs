//! Rebuilding big-endian two's-complement decimals, of a `BYTE_ARRAY` or a
//! `FIXED_LEN_BYTE_ARRAY`, and converting each to a 16- or 32-byte little-endian integer.

use super::super::convert::{convert_decimal_at_128, convert_decimal_at_256};
use super::{
    DeltaByteArrayDecoder, DeltaByteArrayError, LENGTH_BLOCK_COUNT, LengthBlocks, check_fixed_size,
    check_pair,
};
use crate::errors::DecodeError;
use crate::primitives::bounded_u32;

impl DeltaByteArrayDecoder {
    /// Decodes the next `dst.len() / 16` values of `section`, big-endian two's-complement
    /// decimals of a `BYTE_ARRAY` (`fixed_width` `None`) or a `FIXED_LEN_BYTE_ARRAY` of
    /// `fixed_width` bytes, into 16-byte little-endian integers (`Decimal128`), and leaves
    /// `previous` holding the last.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] if a length stream is malformed or holds fewer values than
    /// asked for, a length is negative, a prefix is longer than the value before it, a
    /// value is not `fixed_width` bytes or is longer than 16, or the section ends before
    /// a suffix does.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` is not a multiple of 16.
    pub(crate) fn decode_decimals_128(
        &mut self,
        section: &[u8],
        previous: &mut Vec<u8>,
        fixed_width: Option<u32>,
        dst: &mut [u8],
    ) -> Result<(), DecodeError> {
        self.decode_decimals::<16>(section, previous, fixed_width, dst, convert_decimal_at_128)
    }

    /// Decodes the next `dst.len() / 32` values of `section` into 32-byte little-endian
    /// integers (`Decimal256`), as [`Self::decode_decimals_128`] does into 16.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] as [`Self::decode_decimals_128`] does, for values longer
    /// than 32 bytes.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` is not a multiple of 32.
    pub(crate) fn decode_decimals_256(
        &mut self,
        section: &[u8],
        previous: &mut Vec<u8>,
        fixed_width: Option<u32>,
        dst: &mut [u8],
    ) -> Result<(), DecodeError> {
        self.decode_decimals::<32>(section, previous, fixed_width, dst, convert_decimal_at_256)
    }

    #[inline]
    fn decode_decimals<const SIZE: usize>(
        &mut self,
        section: &[u8],
        previous: &mut Vec<u8>,
        fixed_width: Option<u32>,
        dst: &mut [u8],
        convert: impl Fn(&[u8], usize, usize) -> [u8; SIZE],
    ) -> Result<(), DecodeError> {
        const { assert!(SIZE <= 32) };
        let (outputs, rest) = dst.as_chunks_mut::<SIZE>();
        assert_eq!(rest.len(), 0);
        if outputs.is_empty() {
            return Ok(());
        }
        // Note: each value is rebuilt in a 32-byte stack buffer rather than in `previous`,
        // so it is converted with one fixed-size load. A decimal longer than its output is
        // an error, so no value rebuilt here is longer than 32 bytes; only the value before
        // the first may be, after a skip, and no more than 32 bytes of it can be a prefix.
        let mut value = [0_u8; 32];
        let mut value_size = previous.len();
        let carried_size = value_size.min(value.len());
        value[..carried_size].copy_from_slice(&previous[..carried_size]);
        let suffixes = section
            .get(self.suffixes_offset as usize..)
            .ok_or(DeltaByteArrayError::Truncated)?;
        let mut suffix_position = 0_usize;
        let mut lengths = LengthBlocks::new();
        // Bounded: one pass per block of `outputs`.
        for output_block in outputs.chunks_mut(LENGTH_BLOCK_COUNT) {
            let pairs = self.decode_lengths(section, &mut lengths, output_block.len())?;
            for (pair, output) in pairs.iter().zip(output_block) {
                let (prefix_size, suffix_size) = check_pair(pair, value_size)?;
                let size = prefix_size + suffix_size;
                if let Some(expected) = fixed_width {
                    check_fixed_size(size, expected)?;
                } else if size > SIZE {
                    return Err(DecodeError::DecimalTooWide {
                        value_size: bounded_u32(size),
                        value_size_max: bounded_u32(SIZE),
                    });
                } else {
                    // At most the output's size, which every value of a decimal's
                    // `FIXED_LEN_BYTE_ARRAY` is too: a wider one is unsupported.
                }
                debug_assert!(size <= SIZE);
                if suffix_size > suffixes.len() - suffix_position {
                    return Err(DeltaByteArrayError::Truncated.into());
                }
                value[prefix_size..size]
                    .copy_from_slice(&suffixes[suffix_position..suffix_position + suffix_size]);
                value_size = size;
                suffix_position += suffix_size;
                *output = convert(&value, 0, size);
            }
        }
        previous.clear();
        previous.extend_from_slice(&value[..value_size]);
        self.suffixes_offset += bounded_u32(suffix_position);
        Ok(())
    }
}
