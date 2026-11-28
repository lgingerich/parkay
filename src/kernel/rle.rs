//! Parquet RLE/bit-packed hybrid decoder for 1-bit definition levels (flat nullable
//! columns, `definition_level_max == 1`).
//!
//! For `bit_width == 1`, a bit-packed group of 8 levels is already 1 byte of Arrow
//! validity bits (least significant bit first, `1` = present, `0` = null). Repeated runs
//! become bitmap fills, and bit-packed runs stream directly into [`BitWriter`] fused with
//! popcount.

use super::bitmap::{BitWriter, count_ones_bits};
use super::errors::RleError;

/// Maximum bytes in an unsigned 32-bit LEB128 varint.
const VARINT_LEN_MAX: usize = 5;

/// Reads an unsigned 32-bit LEB128 varint from `input[start..]`, returning
/// `(value, bytes_consumed)`.
///
/// # Errors
///
/// Returns [`RleError::UnexpectedEof`] if the varint is truncated, or
/// [`RleError::HeaderOverflow`] if it exceeds 32 bits.
fn read_rle_varint(input: &[u8], start: usize) -> Result<(u32, u32), RleError> {
    let Some(&first) = input.get(start) else {
        return Err(RleError::UnexpectedEof);
    };
    if first < 0x80 {
        return Ok((u32::from(first), 1));
    }
    read_rle_varint_multi(input, start, first)
}

/// Multi-byte continuation of [`read_rle_varint`] when the leading byte has bit 7 set.
fn read_rle_varint_multi(input: &[u8], start: usize, first: u8) -> Result<(u32, u32), RleError> {
    let mut value = u32::from(first & 0x7F);
    let mut shift = 7_u32;
    for index in 1..VARINT_LEN_MAX {
        let Some(&byte) = input.get(start + index) else {
            return Err(RleError::UnexpectedEof);
        };
        if index == VARINT_LEN_MAX - 1 {
            // The 5th byte holds only the top 4 bits (bits 28..32); any higher bit or
            // continuation bit overflows `u32`.
            if byte >= 0x10 {
                return Err(RleError::HeaderOverflow);
            }
            value |= u32::from(byte) << shift;
            return Ok((value, 5));
        }
        value |= u32::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Ok((value, u32::try_from(index + 1).unwrap_or(5)));
        }
        shift += 7;
    }
    Err(RleError::HeaderOverflow)
}

/// The kind of run currently active in a [`BitRleDecoder`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum RunKind {
    /// A repeated run of `false` (null, `0`).
    #[default]
    RepeatedFalse,
    /// A repeated run of `true` (valid, `1`).
    RepeatedTrue,
    /// A bit-packed run of 8-value groups (1 byte per group for `bit_width == 1`).
    BitPacked,
}

/// Stateful, borrow-free RLE/bit-packed hybrid decoder for `bit_width == 1`.
///
/// Keeps only byte/bit positions and the current run state (never borrows the input
/// slice), so [`ColumnReader`](crate::column::ColumnReader) can store it directly and
/// pass the page's levels slice on each call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BitRleDecoder {
    /// Byte position in the levels slice. For repeated runs this is the start of the
    /// next run header; for bit-packed runs it is the byte holding the next unread bit.
    pos: u32,
    /// Bit offset within `input[pos]` for an in-progress bit-packed run (`0..8`).
    bit_offset: u8,
    /// Kind of the current run.
    run_kind: RunKind,
    /// Values left in the current run.
    run_remaining: u32,
}

/// Classification of a nullable page's definition levels after inspecting the first run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PageLevels {
    /// The first run alone is a repeated run of `1`s covering every value in the page:
    /// the page is proven to have zero nulls.
    #[default]
    AllValid,
    /// The first run alone is a repeated run of `0`s covering every value in the page:
    /// every row in the page is null.
    AllNull,
    /// The page has bit-packed levels or multiple runs; decode on demand with the
    /// already-primed decoder.
    Mixed(BitRleDecoder),
}

impl BitRleDecoder {
    /// Inspects the first run of `input` for a page of `value_count` values (`> 0`).
    ///
    /// A page whose levels begin with one repeated run of `1`s covering at least
    /// `value_count` rows is proven all-valid without decoding anything further; one
    /// beginning with a repeated run of `0`s covering `value_count` rows is proven
    /// all-null. Otherwise returns [`PageLevels::Mixed`] with the first run already
    /// loaded.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if the first run header is malformed, truncated, or holds a
    /// definition level above `1`.
    pub fn classify(input: &[u8], value_count: u32) -> Result<PageLevels, RleError> {
        debug_assert!(value_count > 0);
        let mut decoder = Self::default();
        decoder.next_non_empty_run(input)?;
        if decoder.run_remaining >= value_count {
            match decoder.run_kind {
                RunKind::RepeatedTrue => return Ok(PageLevels::AllValid),
                RunKind::RepeatedFalse => return Ok(PageLevels::AllNull),
                RunKind::BitPacked => {}
            }
        }
        Ok(PageLevels::Mixed(decoder))
    }

    /// Advances past any exhausted or zero-length runs until `self.run_remaining > 0`.
    ///
    /// Bounded: every iteration consumes at least 1 byte from `input` in [`Self::next_run`].
    fn next_non_empty_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        while self.run_remaining == 0 {
            self.next_run(input)?;
        }
        Ok(())
    }

    /// Parses the next run header from `input` at `self.pos`.
    fn next_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        debug_assert_eq!(self.run_remaining, 0);
        debug_assert_eq!(self.bit_offset, 0);
        let (header, header_len) = read_rle_varint(input, self.pos as usize)?;
        self.pos = self
            .pos
            .checked_add(header_len)
            .ok_or(RleError::HeaderOverflow)?;
        if header & 1 == 0 {
            let run_count = header >> 1;
            let Some(&value) = input.get(self.pos as usize) else {
                return Err(RleError::UnexpectedEof);
            };
            self.pos = self.pos.checked_add(1).ok_or(RleError::HeaderOverflow)?;
            self.run_kind = match value {
                0 => RunKind::RepeatedFalse,
                1 => RunKind::RepeatedTrue,
                other => {
                    return Err(RleError::ValueOutOfRange {
                        value: u32::from(other),
                        max: 1,
                    });
                }
            };
            self.run_remaining = run_count;
            self.bit_offset = 0;
        } else {
            let group_count = header >> 1;
            let Some(value_count) = group_count.checked_mul(8) else {
                return Err(RleError::HeaderOverflow);
            };
            self.run_kind = RunKind::BitPacked;
            self.run_remaining = value_count;
            self.bit_offset = 0;
        }
        Ok(())
    }

    /// Validates that `input` holds `take` bits starting at `(self.pos, self.bit_offset)`
    /// and returns `input[self.pos..]`, which covers those bits.
    ///
    /// The rest of `input` is returned, not just the bytes holding the span, so
    /// [`BitWriter::push_bits`] can load a short span as one 8-byte word.
    ///
    /// Uses `u64` and checked arithmetic so untrusted large run lengths cannot overflow
    /// `usize` on 32-bit targets before the bounds check against `input.len()`.
    fn bit_packed_span<'a>(&self, input: &'a [u8], take: u32) -> Result<&'a [u8], RleError> {
        let bit_len = u64::from(self.bit_offset) + u64::from(take);
        let Ok(start_byte) = usize::try_from(self.pos) else {
            return Err(RleError::UnexpectedEof);
        };
        let Ok(byte_len) = usize::try_from(bit_len.div_ceil(8)) else {
            return Err(RleError::UnexpectedEof);
        };
        let Some(end_byte) = start_byte.checked_add(byte_len) else {
            return Err(RleError::UnexpectedEof);
        };
        if end_byte > input.len() {
            return Err(RleError::UnexpectedEof);
        }
        let span = &input[start_byte..];
        // Ensure `usize::from(self.bit_offset) + take as usize` cannot overflow `usize`
        // inside `BitWriter::push_bits` or `count_ones_bits` on 32-bit targets.
        if usize::try_from(bit_len).is_err() {
            return Err(RleError::HeaderOverflow);
        }
        Ok(span)
    }

    /// Advances `(self.pos, self.bit_offset)` by `take` bits inside a bit-packed run.
    fn advance_bit_cursor(&mut self, take: u32) -> Result<(), RleError> {
        let bit_advance = u64::from(self.bit_offset) + u64::from(take);
        let byte_advance = u32::try_from(bit_advance >> 3)
            .ok()
            .and_then(|bytes| self.pos.checked_add(bytes))
            .ok_or(RleError::HeaderOverflow)?;
        self.pos = byte_advance;
        self.bit_offset = u8::try_from(bit_advance & 7).unwrap_or(0);
        Ok(())
    }

    /// Decodes `count` definition levels from `input` straight into `validity` starting
    /// at `dst_bit_offset`, returning the number of valid (`1`) rows decoded.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// repeated definition level above `1`.
    pub fn decode_validity(
        &mut self,
        input: &[u8],
        validity: &mut [u8],
        dst_bit_offset: usize,
        count: u32,
    ) -> Result<u32, RleError> {
        if count == 0 {
            return Ok(0);
        }
        assert!((dst_bit_offset + count as usize).div_ceil(8) <= validity.len());

        let mut writer = BitWriter::new(validity, dst_bit_offset);
        let mut done = 0_u32;
        let mut valid = 0_u32;
        // Bounded: every iteration advances `done` by >= 1 up to `count`, and
        // `next_non_empty_run` consumes >= 1 byte per run header.
        while done < count {
            // Checked here as well as inside the call so a run that continues from the
            // previous batch costs no call.
            if self.run_remaining == 0 {
                self.next_non_empty_run(input)?;
            }
            let take = (count - done).min(self.run_remaining);
            match self.run_kind {
                RunKind::RepeatedFalse => {
                    writer.push_repeated(false, take);
                }
                RunKind::RepeatedTrue => {
                    writer.push_repeated(true, take);
                    valid += take;
                }
                RunKind::BitPacked => {
                    let span = self.bit_packed_span(input, take)?;
                    valid += writer.push_bits(span, usize::from(self.bit_offset), take as usize);
                    self.advance_bit_cursor(take)?;
                }
            }
            self.run_remaining -= take;
            done += take;
        }
        writer.finish();
        Ok(valid)
    }

    /// Skips `count` definition levels in `input` without writing a validity bitmap,
    /// returning the number of valid (`1`) rows skipped so the caller can advance the
    /// dense values cursor.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// repeated definition level above `1`.
    pub fn skip_validity(&mut self, input: &[u8], count: u32) -> Result<u32, RleError> {
        let mut done = 0_u32;
        let mut valid = 0_u32;
        // Bounded as in `decode_validity`.
        while done < count {
            if self.run_remaining == 0 {
                self.next_non_empty_run(input)?;
            }
            let take = (count - done).min(self.run_remaining);
            match self.run_kind {
                RunKind::RepeatedFalse => {}
                RunKind::RepeatedTrue => {
                    valid += take;
                }
                RunKind::BitPacked => {
                    let span = self.bit_packed_span(input, take)?;
                    valid += count_ones_bits(span, usize::from(self.bit_offset), take as usize);
                    self.advance_bit_cursor(take)?;
                }
            }
            self.run_remaining -= take;
            done += take;
        }
        Ok(valid)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::kernel::bitmap::fill_bits;

    /// Test-only run description for generating arbitrary legal 1-bit RLE/bit-packed
    /// streams, including streams arrow-rs never writes (runs of length 1, zero-length
    /// runs, padded final bit-packed groups).
    #[derive(Debug, Clone)]
    enum TestRun {
        Repeated { value: bool, count: u32 },
        BitPacked { bytes: Vec<u8> },
    }

    fn write_varint(out: &mut Vec<u8>, mut value: u32) {
        loop {
            let byte = (value & 0x7F) as u8;
            value >>= 7;
            if value == 0 {
                out.push(byte);
                break;
            }
            out.push(byte | 0x80);
        }
    }

    fn serialize_runs(runs: &[TestRun]) -> (Vec<u8>, Vec<bool>) {
        let mut encoded = Vec::new();
        let mut expected = Vec::new();
        for run in runs {
            match run {
                TestRun::Repeated { value, count } => {
                    write_varint(&mut encoded, count << 1);
                    encoded.push(u8::from(*value));
                    expected.extend(std::iter::repeat_n(*value, *count as usize));
                }
                TestRun::BitPacked { bytes } => {
                    let groups = u32::try_from(bytes.len()).unwrap();
                    write_varint(&mut encoded, (groups << 1) | 1);
                    encoded.extend_from_slice(bytes);
                    for &byte in bytes {
                        for bit in 0..8 {
                            expected.push((byte >> bit) & 1 != 0);
                        }
                    }
                }
            }
        }
        (encoded, expected)
    }

    fn bit_at(bytes: &[u8], index: usize) -> bool {
        (bytes[index >> 3] >> (index & 7)) & 1 != 0
    }

    #[test]
    fn classify_recognizes_all_valid_all_null_and_mixed() {
        let (all_valid, _) = serialize_runs(&[TestRun::Repeated {
            value: true,
            count: 100,
        }]);
        assert_eq!(
            BitRleDecoder::classify(&all_valid, 100),
            Ok(PageLevels::AllValid)
        );
        // Oversized single RLE run still covers the whole page.
        assert_eq!(
            BitRleDecoder::classify(&all_valid, 50),
            Ok(PageLevels::AllValid)
        );

        let (all_null, _) = serialize_runs(&[TestRun::Repeated {
            value: false,
            count: 100,
        }]);
        assert_eq!(
            BitRleDecoder::classify(&all_null, 100),
            Ok(PageLevels::AllNull)
        );

        // Leading zero-length run before an all-valid run still classifies cleanly.
        let (with_zero, _) = serialize_runs(&[
            TestRun::Repeated {
                value: false,
                count: 0,
            },
            TestRun::BitPacked { bytes: vec![] },
            TestRun::Repeated {
                value: true,
                count: 20,
            },
        ]);
        assert_eq!(
            BitRleDecoder::classify(&with_zero, 20),
            Ok(PageLevels::AllValid)
        );

        // A shorter repeated run followed by another run is Mixed.
        let (mixed, _) = serialize_runs(&[
            TestRun::Repeated {
                value: true,
                count: 10,
            },
            TestRun::Repeated {
                value: false,
                count: 5,
            },
        ]);
        assert!(matches!(
            BitRleDecoder::classify(&mixed, 15),
            Ok(PageLevels::Mixed(_))
        ));
    }

    #[test]
    fn malformed_streams_return_errors() {
        // Empty input.
        assert_eq!(
            BitRleDecoder::classify(&[], 1),
            Err(RleError::UnexpectedEof)
        );
        // Truncated varint.
        assert_eq!(
            BitRleDecoder::classify(&[0x80], 1),
            Err(RleError::UnexpectedEof)
        );
        // 5th byte overflow (>= 0x10).
        assert_eq!(
            BitRleDecoder::classify(&[0x80, 0x80, 0x80, 0x80, 0x10], 1),
            Err(RleError::HeaderOverflow)
        );
        // Bit-packed group count overflowing `u32` when multiplied by 8.
        let mut overflow_bp = Vec::new();
        write_varint(&mut overflow_bp, ((u32::MAX / 8 + 1) << 1) | 1);
        assert_eq!(
            BitRleDecoder::classify(&overflow_bp, 1),
            Err(RleError::HeaderOverflow)
        );
        // RLE run missing its value byte.
        assert_eq!(
            BitRleDecoder::classify(&[4], 2),
            Err(RleError::UnexpectedEof)
        );
        // RLE run with level value > 1.
        assert_eq!(
            BitRleDecoder::classify(&[4, 2], 2),
            Err(RleError::ValueOutOfRange { value: 2, max: 1 })
        );
        // Bit-packed run missing payload bytes.
        let PageLevels::Mixed(mut decoder) = BitRleDecoder::classify(&[3], 5).unwrap() else {
            panic!("expected Mixed");
        };
        let mut validity = [0_u8; 1];
        assert_eq!(
            decoder.decode_validity(&[3], &mut validity, 0, 5),
            Err(RleError::UnexpectedEof)
        );
        // Max legal bit-packed group count on a truncated buffer must return UnexpectedEof
        // without overflowing span math on either 32-bit or 64-bit targets.
        let mut huge_bp = Vec::new();
        write_varint(&mut huge_bp, ((u32::MAX / 8) << 1) | 1);
        let PageLevels::Mixed(mut huge_dec) = BitRleDecoder::classify(&huge_bp, 1).unwrap() else {
            panic!("expected Mixed");
        };
        assert_eq!(
            huge_dec.skip_validity(&huge_bp, u32::MAX / 8 * 8),
            Err(RleError::UnexpectedEof)
        );
        let mut huge_validity = [0_u8; 2];
        assert_eq!(
            huge_dec.decode_validity(&huge_bp, &mut huge_validity, 0, 16),
            Err(RleError::UnexpectedEof)
        );
    }

    #[test]
    fn runs_of_length_one_and_padded_final_groups_decode_and_skip() {
        let runs = [
            TestRun::Repeated {
                value: true,
                count: 1,
            },
            TestRun::Repeated {
                value: false,
                count: 0,
            },
            TestRun::BitPacked { bytes: vec![] },
            TestRun::Repeated {
                value: false,
                count: 1,
            },
            TestRun::BitPacked {
                bytes: vec![0b1011_0100],
            },
            TestRun::Repeated {
                value: true,
                count: 3,
            },
            TestRun::BitPacked {
                bytes: vec![0b0101_1010, 0b0000_0111],
            },
        ];
        let (encoded, all_bits) = serialize_runs(&runs);
        // Drop the last 5 padding bits of the final bit-packed group.
        let total = all_bits.len() - 5;
        let expected = &all_bits[..total];

        // Decode in several batch sizes and starting bit offsets.
        for batch_size in [1_u32, 2, 3, 5, 7, 8, 13, 100] {
            for init_offset in [0_usize, 1, 3, 7] {
                let PageLevels::Mixed(mut decoder) =
                    BitRleDecoder::classify(&encoded, u32::try_from(total).unwrap()).unwrap()
                else {
                    panic!("expected Mixed");
                };
                let mut validity = vec![0xAA_u8; (init_offset + total).div_ceil(8)];
                let mut done = 0_usize;
                let mut valid_total = 0_u32;
                while done < total {
                    let take = (total - done).min(batch_size as usize);
                    valid_total += decoder
                        .decode_validity(
                            &encoded,
                            &mut validity,
                            init_offset + done,
                            u32::try_from(take).unwrap(),
                        )
                        .unwrap();
                    done += take;
                }
                let expected_valid: u32 = expected.iter().map(|&b| u32::from(b)).sum();
                assert_eq!(valid_total, expected_valid);
                for (i, &want) in expected.iter().enumerate() {
                    assert_eq!(bit_at(&validity, init_offset + i), want);
                }
            }
        }

        // Skip in chunks and verify valid counts match.
        for skip_size in [1_u32, 3, 7, 8, 100] {
            let PageLevels::Mixed(mut decoder) =
                BitRleDecoder::classify(&encoded, u32::try_from(total).unwrap()).unwrap()
            else {
                panic!("expected Mixed");
            };
            let mut done = 0_usize;
            while done < total {
                let take = (total - done).min(skip_size as usize);
                let got = decoder
                    .skip_validity(&encoded, u32::try_from(take).unwrap())
                    .unwrap();
                let want: u32 = expected[done..done + take]
                    .iter()
                    .map(|&b| u32::from(b))
                    .sum();
                assert_eq!(got, want);
                done += take;
            }
        }
    }

    fn arb_test_run() -> impl Strategy<Value = TestRun> {
        prop_oneof![
            (any::<bool>(), 0_u32..400)
                .prop_map(|(value, count)| TestRun::Repeated { value, count }),
            prop::collection::vec(any::<u8>(), 0..20)
                .prop_map(|bytes| TestRun::BitPacked { bytes }),
        ]
    }

    proptest! {
        #[test]
        fn random_legal_rle_streams_match_reference(
            runs in prop::collection::vec(arb_test_run(), 1..15),
            trim in 0_usize..7,
            batch_sizes in prop::collection::vec(1_u32..140, 1..20),
            init_offset in 0_usize..8,
        ) {
            let (encoded, full_bits) = serialize_runs(&runs);
            if full_bits.is_empty() {
                return Ok(());
            }
            let total = full_bits.len().saturating_sub(trim).max(1);
            let expected = &full_bits[..total];
            let total_u32 = u32::try_from(total).unwrap();

            let classified = BitRleDecoder::classify(&encoded, total_u32).unwrap();
            let mut validity = vec![0x55_u8; (init_offset + total).div_ceil(8)];
            let valid_total = match classified {
                PageLevels::AllValid => {
                    fill_bits(&mut validity, init_offset, total, true);
                    total_u32
                }
                PageLevels::AllNull => {
                    fill_bits(&mut validity, init_offset, total, false);
                    0
                }
                PageLevels::Mixed(mut decoder) => {
                    let mut done = 0_usize;
                    let mut valid = 0_u32;
                    let mut step_index = 0_usize;
                    while done < total {
                        let step = batch_sizes[step_index % batch_sizes.len()] as usize;
                        step_index += 1;
                        let take = (total - done).min(step);
                        valid += decoder
                            .decode_validity(
                                &encoded,
                                &mut validity,
                                init_offset + done,
                                u32::try_from(take).unwrap(),
                            )
                            .unwrap();
                        done += take;
                    }
                    valid
                }
            };

            let expected_valid: u32 = expected.iter().map(|&b| u32::from(b)).sum();
            prop_assert_eq!(valid_total, expected_valid);
            for (i, &want) in expected.iter().enumerate() {
                prop_assert_eq!(bit_at(&validity, init_offset + i), want);
            }
        }

        #[test]
        fn arbitrary_bytes_never_panic_rle(
            input in prop::collection::vec(any::<u8>(), 0..128),
            count in 1_u32..256,
        ) {
            if let Ok(PageLevels::Mixed(mut decoder)) = BitRleDecoder::classify(&input, count) {
                let mut validity = vec![0_u8; (count as usize).div_ceil(8)];
                let _ = decoder.decode_validity(&input, &mut validity, 0, count);
            }
            if let Ok(PageLevels::Mixed(mut decoder)) = BitRleDecoder::classify(&input, count) {
                let _ = decoder.skip_validity(&input, count);
            }
        }
    }
}
