//! The general `0..=32`-bit front end: dictionary indices (`RLE_DICTIONARY` /
//! `PLAIN_DICTIONARY`).

use super::core::{HybridCore, RunKind};
use crate::errors::RleError;
use crate::primitives::{unpack_group_padded, unpack_groups_u32};

/// One decoded chunk yielded by [`IntRleDecoder::decode_next_run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RleChunk {
    /// `count` identical copies of `value` (already validated `< max_exclusive`).
    Repeated {
        /// The repeated value.
        value: u32,
        /// Number of repetitions (`>= 1`).
        count: usize,
    },
    /// `count` validated values written into the caller's scratch buffer (`buf[..count]`).
    Values {
        /// Number of values written (`>= 1`).
        count: usize,
    },
}

/// Stateful, borrow-free RLE/bit-packed hybrid decoder for bit widths `0..=32`.
///
/// Keeps only positions, the current run, and at most one partial 8-value bit-packed
/// group (48 bytes, `Copy`), so callers store it directly and rewind with a copy when a
/// variable-width output buffer fills mid-page.
///
/// The core's `offset` counts the group's values still buffered. They are always the
/// last `offset` lanes of `group_buf`: a group cut short by the end of the stream is
/// unpacked into the high lanes, so its first value is not at lane 0.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IntRleDecoder {
    core: HybridCore<u32>,
    /// Values of the most recently unpacked partial group.
    group_buf: [u32; 8],
}

const _: () = assert!(size_of::<IntRleDecoder>() == 48);

impl IntRleDecoder {
    /// A decoder at the start of a hybrid stream with `bit_width` bits per value
    /// (`0..=32`).
    ///
    /// # Errors
    ///
    /// Returns [`RleError::InvalidBitWidth`] if `bit_width > 32`.
    pub(crate) fn new(bit_width: u8) -> Result<Self, RleError> {
        if bit_width > 32 {
            return Err(RleError::InvalidBitWidth { bit_width });
        }
        Ok(Self {
            core: HybridCore::new(bit_width),
            group_buf: [0; 8],
        })
    }

    /// Returns `true` when every `bit_width`-bit unsigned integer is strictly less than
    /// `max_exclusive`, proving all unpacked bit-packed values in range with zero
    /// per-value checks.
    #[must_use]
    const fn values_bounded_by_bit_width(&self, max_exclusive: u32) -> bool {
        self.core.bit_width < 32 && (1_u64 << self.core.bit_width) <= (max_exclusive as u64)
    }

    /// The buffered values of the current partial group still to be read.
    fn buffered(&self) -> &[u32] {
        &self.group_buf[8 - usize::from(self.core.offset)..]
    }

    /// The bytes at `pos` of the bit-packed groups holding the next `value_count`
    /// values, with their length.
    ///
    /// Some writers end a page's final group at the byte holding its last value instead
    /// of padding the group to `bit_width` bytes, and arrow-rs reads them. So the span is
    /// cut short at the end of `input` as long as every requested value's bits are there.
    fn bit_packed_bytes<'a>(
        &self,
        input: &'a [u8],
        value_count: u32,
    ) -> Result<(&'a [u8], u32), RleError> {
        let bit_width = u64::from(self.core.bit_width);
        let group_size = u64::from(value_count.div_ceil(8)) * bit_width;
        let needed_size = (u64::from(value_count) * bit_width).div_ceil(8);
        let Some(available) = input.get(self.core.pos as usize..) else {
            return Err(RleError::UnexpectedEof);
        };
        let size = group_size.min(available.len() as u64);
        if size < needed_size {
            return Err(RleError::UnexpectedEof);
        }
        let Ok(size_u32) = u32::try_from(size) else {
            return Err(RleError::HeaderOverflow);
        };
        Ok((&available[..size_u32 as usize], size_u32))
    }

    /// Unpacks the bit-packed group in `packed` into the high lanes of `group_buf`,
    /// marking `consumed` of its values as already taken, and returns the consumed
    /// values.
    ///
    /// `packed` is shorter than `bit_width` bytes only for a truncated final group (see
    /// [`bit_packed_bytes`](Self::bit_packed_bytes)). Then it is zero-padded to unpack, and
    /// only the values its bytes fully hold are kept, so asking for more is an error
    /// rather than a padding zero.
    fn unpack_tail_group(&mut self, packed: &[u8], consumed: u8) -> &[u32] {
        let group_size = usize::from(self.core.bit_width);
        if packed.len() == group_size {
            unpack_groups_u32(packed, &mut self.group_buf, self.core.bit_width);
            self.core.offset = 8 - consumed;
            return &self.group_buf[..usize::from(consumed)];
        }
        debug_assert!(packed.len() < group_size);
        let group: [u32; 8] = unpack_group_padded(packed, self.core.bit_width);
        // `packed.len() < group_size` makes this less than 8.
        let group_len = packed.len() * 8 / group_size;
        debug_assert!(usize::from(consumed) <= group_len);
        let start = 8 - group_len;
        self.group_buf[start..].copy_from_slice(&group[..group_len]);
        self.core.offset = u8::try_from(group_len).unwrap_or(0) - consumed;
        &self.group_buf[start..start + usize::from(consumed)]
    }

    /// Advances the current bit-packed run by `take` values (`<= run_remaining`),
    /// unpacking into `dst` when `Some` and buffering any unread tail values of the final
    /// partial 8-value group in `group_buf`.
    fn step_bit_packed(
        &mut self,
        input: &[u8],
        take: u32,
        dst: Option<&mut [u32]>,
    ) -> Result<(), RleError> {
        let full_groups = take / 8;
        let tail = take % 8;
        let total_groups = full_groups + u32::from(tail > 0);
        let (packed, byte_len) = self.bit_packed_bytes(input, take)?;
        let full_values = full_groups as usize * 8;
        let full_bytes = full_groups as usize * usize::from(self.core.bit_width);
        if let Some(buf) = dst {
            if full_groups > 0 {
                unpack_groups_u32(
                    &packed[..full_bytes],
                    &mut buf[..full_values],
                    self.core.bit_width,
                );
            }
            if tail > 0 {
                // `tail < 8`.
                let consumed =
                    self.unpack_tail_group(&packed[full_bytes..], u8::try_from(tail).unwrap_or(0));
                buf[full_values..full_values + tail as usize].copy_from_slice(consumed);
            }
        } else if tail > 0 {
            self.unpack_tail_group(&packed[full_bytes..], u8::try_from(tail).unwrap_or(0));
        }
        self.core.pos = self
            .core
            .pos
            .checked_add(byte_len)
            .ok_or(RleError::HeaderOverflow)?;
        self.core.run_remaining -= total_groups * 8;
        Ok(())
    }

    /// Decodes the next chunk of up to `max_count` values (`max_count > 0`) from `input`,
    /// validating that every decoded value is strictly less than `max_exclusive`.
    ///
    /// Repeated runs are returned as [`RleChunk::Repeated`] without writing to `buf`;
    /// bit-packed runs (and buffered partial groups) unpack up to `max_count.min(buf.len())`
    /// values into `buf` and return [`RleChunk::Values`].
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// value `>= max_exclusive`.
    pub(crate) fn decode_next_run(
        &mut self,
        input: &[u8],
        buf: &mut [u32],
        max_count: usize,
        max_exclusive: u32,
    ) -> Result<RleChunk, RleError> {
        debug_assert!(max_count > 0);
        debug_assert_ne!(buf.len(), 0);

        // For `bit_width == 0`, an empty payload represents an unlimited stream of zeros
        // (e.g. a 1-entry dictionary where Parquet writes only the 1-byte `bit_width = 0`).
        if self.core.bit_width == 0 && input.is_empty() {
            if max_exclusive == 0 {
                return Err(RleError::ValueOutOfRange { value: 0, max: 0 });
            }
            return Ok(RleChunk::Repeated {
                value: 0,
                count: max_count,
            });
        }

        // Drain leftover values from an already-unpacked partial 8-value group first.
        let buffered = self.buffered();
        if !buffered.is_empty() {
            let take = max_count.min(buf.len()).min(buffered.len());
            buf[..take].copy_from_slice(&buffered[..take]);
            if !self.values_bounded_by_bit_width(max_exclusive) {
                validate_indices(&buf[..take], max_exclusive)?;
            }
            self.core.offset -= u8::try_from(take).unwrap_or(0);
            return Ok(RleChunk::Values { count: take });
        }

        if self.core.run_remaining == 0 {
            self.core.next_non_empty_run(input)?;
        }

        match self.core.kind {
            RunKind::Repeated => {
                if self.core.run_value >= max_exclusive {
                    return Err(RleError::ValueOutOfRange {
                        value: self.core.run_value,
                        max: max_exclusive.saturating_sub(1),
                    });
                }
                let take = max_count.min(self.core.run_remaining as usize);
                self.core.run_remaining -= u32::try_from(take).unwrap_or(u32::MAX);
                Ok(RleChunk::Repeated {
                    value: self.core.run_value,
                    count: take,
                })
            }
            RunKind::BitPacked => {
                let take = max_count
                    .min(buf.len())
                    .min(self.core.run_remaining as usize);
                // `take <= run_remaining`, a `u32`.
                let take_u32 = u32::try_from(take).ok().ok_or(RleError::HeaderOverflow)?;
                self.step_bit_packed(input, take_u32, Some(&mut buf[..take]))?;
                if !self.values_bounded_by_bit_width(max_exclusive) {
                    validate_indices(&buf[..take], max_exclusive)?;
                }
                Ok(RleChunk::Values { count: take })
            }
        }
    }

    /// Skips `count` values in `input` without writing output or unpacking full
    /// bit-packed groups.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated or overflows a run header.
    pub(crate) fn skip(&mut self, input: &[u8], count: u32) -> Result<(), RleError> {
        if count == 0 || (self.core.bit_width == 0 && input.is_empty()) {
            return Ok(());
        }
        let mut remaining = count;
        while remaining > 0 {
            let buffered = u32::from(self.core.offset);
            if buffered > 0 {
                let take = remaining.min(buffered);
                self.core.offset -= u8::try_from(take).unwrap_or(0);
                remaining -= take;
                continue;
            }
            if self.core.run_remaining == 0 {
                self.core.next_non_empty_run(input)?;
            }
            let take = remaining.min(self.core.run_remaining);
            match self.core.kind {
                RunKind::Repeated => {
                    self.core.run_remaining -= take;
                }
                RunKind::BitPacked => {
                    self.step_bit_packed(input, take, None)?;
                }
            }
            remaining -= take;
        }
        Ok(())
    }
}

/// Validates that every index in `values` is strictly less than `max_exclusive`, folding
/// the maximum so the loop auto-vectorizes and branches once per block.
fn validate_indices(values: &[u32], max_exclusive: u32) -> Result<(), RleError> {
    if max_exclusive == 0 {
        if let Some(&first) = values.first() {
            return Err(RleError::ValueOutOfRange {
                value: first,
                max: 0,
            });
        }
        return Ok(());
    }
    let max_val = values.iter().copied().fold(0_u32, u32::max);
    if max_val >= max_exclusive {
        return Err(RleError::ValueOutOfRange {
            value: max_val,
            max: max_exclusive - 1,
        });
    }
    Ok(())
}
