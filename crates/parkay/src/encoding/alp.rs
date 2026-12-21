//! Decoding Parquet `ALP` (`ALP = 10`, Adaptive Lossless floating-Point) values sections
//! and pages of `FLOAT` and `DOUBLE` values.
//!
//! An ALP values section consists of a 7-byte header (`compression_mode`,
//! `integer_encoding`, `log_vector_size`, `num_elements`), a `u32` little-endian vector
//! offset table (`num_vectors * 4` bytes, offsets relative to the start of the offset
//! table), and contiguous self-describing vectors of up to `1 << log_vector_size` values
//! each. Every vector stores `AlpInfo` (`exponent`, `factor`, `num_exceptions`),
//! `ForInfo` (`frame_of_reference`, `bit_width`), LSB-first bit-packed unsigned deltas,
//! `u16` exception positions, and raw IEEE-754 exception values (preserving NaN payloads
//! bit-for-bit).
//!
//! [`AlpDecoder`] is a `Copy`, borrow-free cursor holding only byte offsets and the
//! active vector's parsed metadata. Vectors are parsed and validated on demand; skips
//! jump across whole vectors in O(1) via the offset table and seek within a vector in
//! O(1) without unpacking.

use std::cmp::Ordering;
use std::num::{NonZeroU8, NonZeroU16};

use fearless_simd::{f32x4, f64x2, i32x4, i64x2, prelude::*, u8x16, u32x4, u64x2};

use crate::encoding::ScalarCompareOp;
use crate::errors::AlpError;
use crate::primitives::{
    Bits, BitsMut, PackedU32Sink, PackedU32SinkFactory, PackedU64Sink, PackedU64SinkFactory,
    and_bits_in_place, any_bit_set, drive_packed_u32, drive_packed_u64, fill_bits_preserving,
    pack_groups_u32, pack_groups_u64, unpack_group_padded, unpack_groups_u32, unpack_groups_u64,
};

/// Byte length of the ALP page-level header.
const ALP_HEADER_SIZE: usize = 7;
/// Only compression mode defined in Parquet 2.14.0 (0 = ALP).
const ALP_COMPRESSION_MODE: u8 = 0;
/// Only integer encoding defined in Parquet 2.14.0 (0 = FOR + bit-packing).
const ALP_INTEGER_ENCODING: u8 = 0;
/// Minimum legal `log_vector_size` (vector size 8).
const ALP_LOG_VECTOR_SIZE_MIN: u8 = 3;
/// Maximum legal `log_vector_size` (vector size 32,768).
const ALP_LOG_VECTOR_SIZE_MAX: u8 = 15;
/// Maximum legal decimal exponent for `FLOAT`.
const ALP_EXPONENT_MAX_F32: u8 = 10;
/// Maximum legal decimal exponent for `DOUBLE`.
const ALP_EXPONENT_MAX_F64: u8 = 18;
/// Byte length of per-vector `AlpInfo` (`exponent`, `factor`, `num_exceptions`).
const ALP_INFO_SIZE: u32 = 4;
/// Byte length of a `FLOAT` vector header (`AlpInfo` + `i32` FOR + `bit_width`).
const FLOAT_VECTOR_HEADER_SIZE: u32 = ALP_INFO_SIZE + 4 + 1;
/// Byte length of a `DOUBLE` vector header (`AlpInfo` + `i64` FOR + `bit_width`).
const DOUBLE_VECTOR_HEADER_SIZE: u32 = ALP_INFO_SIZE + 8 + 1;
/// Values in one bit-packed group: 8, so every full group ends on a byte boundary.
const GROUP_VALUE_COUNT: usize = 8;
/// Values unpacked onto the stack per tile in the staged decode path (512 B for `FLOAT`,
/// 1 KiB for `DOUBLE`, L1-resident).
const TILE_VALUE_COUNT: usize = 128;

const _: () = assert!(TILE_VALUE_COUNT.is_multiple_of(GROUP_VALUE_COUNT));
const _: () = assert!((1_usize << ALP_LOG_VECTOR_SIZE_MIN).is_multiple_of(GROUP_VALUE_COUNT));

/// Correctly-rounded IEEE-754 `10^0..=10^10` for `FLOAT` ALP decoding.
const POW10_F32: [f32; 11] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10];

/// Correctly-rounded IEEE-754 `10^0..=10^-10` for `FLOAT` ALP decoding.
const NEG_POW10_F32: [f32; 11] = [
    1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10,
];

/// Correctly-rounded IEEE-754 `10^0..=10^18` for `DOUBLE` ALP decoding.
const POW10_F64: [f64; 19] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18,
];

/// Correctly-rounded IEEE-754 `10^0..=10^-18` for `DOUBLE` ALP decoding.
const NEG_POW10_F64: [f64; 19] = [
    1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14,
    1e-15, 1e-16, 1e-17, 1e-18,
];

/// The values of an `ALP` values section: the physical types that allow the encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AlpValueType {
    /// `FLOAT`: 4-byte IEEE-754 single-precision values (`exponent <= 10`, `bit_width <= 32`).
    Float,
    /// `DOUBLE`: 8-byte IEEE-754 double-precision values (`exponent <= 18`, `bit_width <= 64`).
    Double,
}

impl AlpValueType {
    /// Bytes in one value as written out: 4 or 8.
    #[must_use]
    pub(crate) const fn value_size(self) -> usize {
        match self {
            Self::Float => 4,
            Self::Double => 8,
        }
    }

    const fn vector_header_size(self) -> u32 {
        match self {
            Self::Float => FLOAT_VECTOR_HEADER_SIZE,
            Self::Double => DOUBLE_VECTOR_HEADER_SIZE,
        }
    }

    const fn exponent_max(self) -> u8 {
        match self {
            Self::Float => ALP_EXPONENT_MAX_F32,
            Self::Double => ALP_EXPONENT_MAX_F64,
        }
    }

    const fn bit_width_max(self) -> u8 {
        match self {
            Self::Float => 32,
            Self::Double => 64,
        }
    }
}

/// Stateful, borrow-free decoder of one Parquet `ALP` values section.
///
/// Keeps only offsets and the currently active vector's metadata, so it is `Copy` and
/// allocates nothing. Vectors are parsed and validated lazily when reached; multi-vector
/// skips jump straight to the landing vector via the page's offset table.
///
/// After any decoding or skipping method returns `Err`, the decoder's state is
/// unspecified; callers that need to retry or inspect partial progress must copy it
/// beforehand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AlpDecoder {
    /// Total non-null elements declared in the ALP page header.
    num_elements: u32,
    /// Elements decoded or skipped so far (`0..=num_elements`).
    elements_read: u32,
    /// Number of vectors in the page (`ceil(num_elements / vector_size)`).
    vector_count: u32,
    /// Expected byte offset (relative to `stream[ALP_HEADER_SIZE..]`) of the next vector
    /// to parse.
    expected_vector_offset: u32,
    /// Parsed metadata and stream offsets for the currently loaded vector, or `None` when
    /// no vector is loaded yet (or the previous vector was completely consumed).
    active: Option<ActiveVector>,
    /// `log2(vector_size)` from the header (`3..=15`), or `None` only for a 0-byte
    /// all-null section with no 7-byte header.
    log_vector_size: Option<NonZeroU8>,
    /// Physical float type of the section.
    value_type: AlpValueType,
}

/// Maximum rows per sub-block evaluated into a 32-byte (`256`-bit) stack match mask.
const EVAL_BLOCK_ROWS: u32 = 256;

/// Compressed-domain predicate rule over a monotonic ALP vector's non-exception deltas
/// (`0..=max_delta`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VectorDeltaRule {
    /// Zero non-exception deltas match.
    AllFalse,
    /// Every non-exception delta matches.
    AllTrue,
    /// Non-exception delta `d` matches iff `low <= d && d <= high`.
    InRange { low: u64, high: u64 },
    /// Non-exception delta `d` matches iff `d < low || d > high`.
    OutsideRange { low: u64, high: u64 },
}

/// Parsed metadata and stream offsets for the currently loaded ALP vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActiveVector {
    /// Absolute byte offset in `stream` of the current vector's `PackedValues`.
    packed_start: u32,
    /// Absolute byte offset in `stream` of the current vector's `ExceptionPositions`.
    exceptions_pos_start: u32,
    /// Absolute byte offset in `stream` of the current vector's `ExceptionValues`.
    exceptions_val_start: u32,
    /// Current vector's frame of reference as unsigned bits (zero-extended for `FLOAT`).
    frame_of_reference: u64,
    /// Elements remaining in the currently loaded vector (always non-zero while loaded;
    /// provides the niche for `Option<ActiveVector>`).
    vector_left: NonZeroU16,
    /// Exception count of the currently loaded vector.
    num_exceptions: u16,
    /// Ordering, scratch-cache, and cursor state for this vector's exception positions.
    exceptions: ExceptionState,
    /// Current vector's decimal exponent.
    exponent: u8,
    /// Current vector's decimal factor (`<= exponent`).
    factor: u8,
    /// Current vector's delta bit width (`0..=32` or `0..=64`).
    bit_width: u8,
}

/// Ordering, scratch-cache, and cursor state for the active ALP vector's exception
/// positions. Flattened into one 4-byte enum so [`Option<ActiveVector>`] stays 32 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExceptionState {
    /// Wire positions are non-decreasing; next index to inspect is known.
    SortedAt(u16),
    /// Wire positions are non-decreasing; must binary-search after an intra-vector skip.
    SortedNeedsSearch,
    /// Wire positions are unsorted and have not yet been sorted into `unsorted_scratch`.
    UnsortedPending,
    /// Wire positions are unsorted and sorted in `unsorted_scratch`; next index is known.
    UnsortedCachedAt(u16),
    /// Wire positions are unsorted and sorted in `unsorted_scratch`; must binary-search.
    UnsortedCachedNeedsSearch,
}

impl ExceptionState {
    #[inline]
    const fn invalidate_cursor(&mut self) {
        match self {
            Self::SortedAt(_) => *self = Self::SortedNeedsSearch,
            Self::UnsortedCachedAt(_) => *self = Self::UnsortedCachedNeedsSearch,
            Self::SortedNeedsSearch | Self::UnsortedPending | Self::UnsortedCachedNeedsSearch => {}
        }
    }
}

const _: () = assert!(size_of::<ExceptionState>() == 4);
const _: () = assert!(size_of::<Option<ActiveVector>>() == 32);
const _: () = assert!(size_of::<AlpDecoder>() <= 56);

impl AlpDecoder {
    /// A decoder for an empty (0-byte) values section holding no elements.
    #[must_use]
    const fn empty(value_type: AlpValueType) -> Self {
        Self {
            num_elements: 0,
            elements_read: 0,
            vector_count: 0,
            expected_vector_offset: 0,
            active: None,
            log_vector_size: None,
            value_type,
        }
    }

    #[inline]
    const fn log_vector_size(&self) -> u8 {
        match self.log_vector_size {
            Some(log) => log.get(),
            None => 0,
        }
    }

    #[inline]
    fn consume_active(&mut self, count: u16) {
        self.elements_read += u32::from(count);
        if let Some(active) = &mut self.active {
            match NonZeroU16::new(active.vector_left.get() - count) {
                Some(rem) => active.vector_left = rem,
                None => self.active = None,
            }
        }
    }

    /// Creates a decoder at the first value of `stream`, checking the 7-byte ALP header
    /// and that the offset table fits in `stream`.
    ///
    /// An empty `stream` holds no values (an all-null page may omit the values section).
    ///
    /// # Errors
    ///
    /// Returns [`AlpError`] if `stream` exceeds `u32::MAX` bytes, the header is truncated,
    /// names an unsupported compression mode or integer encoding, has a `log_vector_size`
    /// outside `3..=15`, has a negative element count, or if the offset table extends past
    /// `stream`.
    pub(crate) fn new(stream: &[u8], value_type: AlpValueType) -> Result<Self, AlpError> {
        if stream.is_empty() {
            return Ok(Self::empty(value_type));
        }
        // Every byte offset in the section must fit in `u32`.
        if u32::try_from(stream.len()).is_err() {
            return Err(AlpError::StreamTooLarge);
        }
        let Some((header, body)) = stream.split_first_chunk::<ALP_HEADER_SIZE>() else {
            return Err(AlpError::UnexpectedEof);
        };
        let compression_mode = header[0];
        if compression_mode != ALP_COMPRESSION_MODE {
            return Err(AlpError::UnsupportedCompressionMode {
                mode: compression_mode,
            });
        }
        let integer_encoding = header[1];
        if integer_encoding != ALP_INTEGER_ENCODING {
            return Err(AlpError::UnsupportedIntegerEncoding {
                encoding: integer_encoding,
            });
        }
        let log_vector_size = header[2];
        if !(ALP_LOG_VECTOR_SIZE_MIN..=ALP_LOG_VECTOR_SIZE_MAX).contains(&log_vector_size) {
            return Err(AlpError::InvalidLogVectorSize { log_vector_size });
        }
        let num_elements_i32 = i32::from_le_bytes([header[3], header[4], header[5], header[6]]);
        if num_elements_i32 < 0 {
            return Err(AlpError::NegativeElementCount {
                count: num_elements_i32,
            });
        }
        let num_elements = num_elements_i32.cast_unsigned();
        let vector_count = if num_elements == 0 {
            0
        } else {
            ((num_elements - 1) >> log_vector_size) + 1
        };
        // At most `2^28` vectors (`i32::MAX` elements, at least 8 a vector), so their
        // 4-byte offsets fit a `u32`.
        const {
            assert!(
                ((i32::MAX.cast_unsigned() >> ALP_LOG_VECTOR_SIZE_MIN) + 1)
                    .checked_mul(4)
                    .is_some()
            );
        }
        let expected_vector_offset = vector_count * 4;
        if expected_vector_offset as usize > body.len() {
            return Err(AlpError::UnexpectedEof);
        }
        Ok(Self {
            num_elements,
            elements_read: 0,
            vector_count,
            expected_vector_offset,
            active: None,
            log_vector_size: NonZeroU8::new(log_vector_size),
            value_type,
        })
    }

    /// Physical type of the values this section holds.
    #[must_use]
    pub(crate) const fn value_type(&self) -> AlpValueType {
        self.value_type
    }

    /// Number of non-null values declared by the ALP header (0 for an empty section).
    #[must_use]
    pub(crate) const fn value_count(&self) -> u32 {
        self.num_elements
    }

    /// Bytes of `stream` consumed once all elements have been read or skipped.
    ///
    /// For an empty 0-byte section this is `0`; for a header-only section (`num_elements ==
    /// 0`) this is `7`; otherwise it is the end of the last vector parsed (or `stream.len()`
    /// if a skip jumped straight to the end).
    #[must_use]
    pub(crate) const fn size_read(&self) -> u64 {
        if self.log_vector_size.is_some() {
            ALP_HEADER_SIZE as u64 + self.expected_vector_offset as u64
        } else {
            0
        }
    }

    /// Checks, at the page's last row, that every value declared in the ALP header was
    /// consumed.
    ///
    /// # Errors
    ///
    /// Returns [`AlpError::ValueCount`] if values remain unread.
    pub(crate) const fn check_values_read(&self) -> Result<(), AlpError> {
        if self.elements_read != self.num_elements {
            return Err(AlpError::ValueCount {
                value_count: self.num_elements,
                read: self.elements_read as u64,
            });
        }
        Ok(())
    }

    /// Evaluates a `FLOAT` comparison operator directly on ALP's compressed vectors over
    /// `count` dense values, combining the result into `selection` in place with bitwise
    /// AND.
    ///
    /// # Errors
    ///
    /// Returns [`AlpError`] if fewer than `count` values remain or a touched vector is
    /// malformed.
    pub(crate) fn eval_f32(
        &mut self,
        stream: &[u8],
        op: ScalarCompareOp<f32>,
        selection: BitsMut<'_>,
        count: u32,
        unsorted_scratch: &mut Vec<u32>,
    ) -> Result<(), AlpError> {
        debug_assert_eq!(self.value_type, AlpValueType::Float);
        self.eval_typed::<f32, 4>(stream, op, false, selection, count, unsorted_scratch)
    }

    /// Evaluates a `FLOAT` comparison operator under IEEE 754 `totalOrder` directly on
    /// ALP's compressed vectors over `count` dense values, combining the result into
    /// `selection` in place with bitwise AND.
    ///
    /// # Errors
    ///
    /// Returns [`AlpError`] if fewer than `count` values remain or a touched vector is
    /// malformed.
    pub(crate) fn eval_f32_total(
        &mut self,
        stream: &[u8],
        op: ScalarCompareOp<f32>,
        selection: BitsMut<'_>,
        count: u32,
        unsorted_scratch: &mut Vec<u32>,
    ) -> Result<(), AlpError> {
        debug_assert_eq!(self.value_type, AlpValueType::Float);
        self.eval_typed::<f32, 4>(stream, op, true, selection, count, unsorted_scratch)
    }

    /// Evaluates a `DOUBLE` comparison operator directly on ALP's compressed vectors over
    /// `count` dense values, combining the result into `selection` in place with bitwise
    /// AND.
    ///
    /// # Errors
    ///
    /// Returns [`AlpError`] if fewer than `count` values remain or a touched vector is
    /// malformed.
    pub(crate) fn eval_f64(
        &mut self,
        stream: &[u8],
        op: ScalarCompareOp<f64>,
        selection: BitsMut<'_>,
        count: u32,
        unsorted_scratch: &mut Vec<u32>,
    ) -> Result<(), AlpError> {
        debug_assert_eq!(self.value_type, AlpValueType::Double);
        self.eval_typed::<f64, 8>(stream, op, false, selection, count, unsorted_scratch)
    }

    /// Evaluates a `DOUBLE` comparison operator under IEEE 754 `totalOrder` directly on
    /// ALP's compressed vectors over `count` dense values, combining the result into
    /// `selection` in place with bitwise AND.
    ///
    /// # Errors
    ///
    /// Returns [`AlpError`] if fewer than `count` values remain or a touched vector is
    /// malformed.
    pub(crate) fn eval_f64_total(
        &mut self,
        stream: &[u8],
        op: ScalarCompareOp<f64>,
        selection: BitsMut<'_>,
        count: u32,
        unsorted_scratch: &mut Vec<u32>,
    ) -> Result<(), AlpError> {
        debug_assert_eq!(self.value_type, AlpValueType::Double);
        self.eval_typed::<f64, 8>(stream, op, true, selection, count, unsorted_scratch)
    }

    /// Type-specialized compressed-domain evaluation loop for `f32` (`W = 4`) or `f64`
    /// (`W = 8`).
    ///
    /// - Skips whole unselected vectors in `O(1)` via the offset table without parsing
    ///   their headers or unpacking deltas.
    /// - Prunes whole monotonic vectors in `O(1)` when `num_exceptions == 0` and the
    ///   resolved [`VectorDeltaRule`] is `AllFalse` or `AllTrue`.
    /// - Evaluates non-trivial spans in 128-element tiles in unsigned integer delta space,
    ///   then patches any exceptions in last-write-wins order.
    fn eval_typed<T: AlpFloat<W>, const W: usize>(
        &mut self,
        stream: &[u8],
        op: ScalarCompareOp<T>,
        total_order: bool,
        selection: BitsMut<'_>,
        count: u32,
        unsorted_scratch: &mut Vec<u32>,
    ) -> Result<(), AlpError> {
        if count == 0 {
            return Ok(());
        }
        let remaining = self.num_elements - self.elements_read;
        if count > remaining {
            return Err(AlpError::ValueCount {
                value_count: self.num_elements,
                read: u64::from(self.elements_read) + u64::from(count),
            });
        }
        let BitsMut {
            bytes: sel_bytes,
            bit_offset: sel_bit_offset,
        } = selection;
        let sel_base = sel_bit_offset as u32;
        let mut cached_rule: Option<(u64, u8, u8, u8, Option<VectorDeltaRule>)> = None;
        let mut done = 0_u32;

        // Bounded: every iteration advances `done` by at least 1 (`take >= 1`).
        while done < count {
            let left = count - done;
            // If no vector is loaded yet, jump straight past whole unselected vectors via
            // the offset table without parsing their headers.
            let active = if let Some(active) = self.active {
                active
            } else {
                let vector_size = 1_u32 << self.log_vector_size();
                let in_vector = self.elements_read & (vector_size - 1);
                let to_vector_end = (vector_size - in_vector).min(left);
                if !any_bit_set(sel_bytes, sel_base + done, to_vector_end) {
                    self.skip(stream, to_vector_end)?;
                    done += to_vector_end;
                    continue;
                }
                self.load_current_vector(stream)?
            };

            let vector_left = active.vector_left.get();
            let take = left.min(u32::from(vector_left));
            if !any_bit_set(sel_bytes, sel_base + done, take) {
                self.skip(stream, take)?;
                done += take;
                continue;
            }

            let rule_key = (
                active.frame_of_reference,
                active.exponent,
                active.factor,
                active.bit_width,
            );
            let rule = match cached_rule {
                Some((for_bits, exp, fac, bw, cached)) if (for_bits, exp, fac, bw) == rule_key => {
                    cached
                }
                Some(_) | None => {
                    let resolved = resolve_delta_rule::<T, W>(active, op, total_order);
                    cached_rule = Some((rule_key.0, rule_key.1, rule_key.2, rule_key.3, resolved));
                    resolved
                }
            };

            // Vector-level O(1) pruning when no exceptions exist in this vector.
            if active.num_exceptions == 0 {
                match rule {
                    Some(VectorDeltaRule::AllFalse) => {
                        fill_bits_preserving(
                            BitsMut {
                                bytes: sel_bytes,
                                bit_offset: sel_bit_offset + done as usize,
                            },
                            take,
                            false,
                        );
                        self.skip(stream, take)?;
                        done += take;
                        continue;
                    }
                    Some(VectorDeltaRule::AllTrue) => {
                        self.skip(stream, take)?;
                        done += take;
                        continue;
                    }
                    Some(
                        VectorDeltaRule::InRange { .. } | VectorDeltaRule::OutsideRange { .. },
                    )
                    | None => {}
                }
            }

            self.eval_active_vector::<T, W>(
                stream,
                BitsMut {
                    bytes: sel_bytes,
                    bit_offset: sel_bit_offset + done as usize,
                },
                take,
                op,
                total_order,
                rule,
                unsorted_scratch,
            )?;
            done += take;
        }
        Ok(())
    }

    /// Evaluates `take` elements of the active vector in [`EVAL_BLOCK_ROWS`]-element
    /// sub-blocks, allocating a stack delta tile only for `InRange`/`OutsideRange` rules.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal ALP vector loop forwarding operator, order mode, rule, and scratch"
    )]
    fn eval_active_vector<T: AlpFloat<W>, const W: usize>(
        &mut self,
        stream: &[u8],
        selection: BitsMut<'_>,
        take: u32,
        op: ScalarCompareOp<T>,
        total_order: bool,
        rule: Option<VectorDeltaRule>,
        unsorted_scratch: &mut Vec<u32>,
    ) -> Result<(), AlpError> {
        match rule {
            Some(
                delta_rule @ (VectorDeltaRule::InRange { .. }
                | VectorDeltaRule::OutsideRange { .. }),
            ) => {
                let mut tile = [T::Int::default(); TILE_VALUE_COUNT];
                self.eval_active_vector_blocks::<T, W>(
                    stream,
                    selection,
                    take,
                    op,
                    total_order,
                    Some(delta_rule),
                    Some(&mut tile),
                    unsorted_scratch,
                )
            }
            Some(VectorDeltaRule::AllFalse | VectorDeltaRule::AllTrue) | None => self
                .eval_active_vector_blocks::<T, W>(
                    stream,
                    selection,
                    take,
                    op,
                    total_order,
                    rule,
                    None,
                    unsorted_scratch,
                ),
        }
    }

    /// Walks `take` elements of the active vector in [`EVAL_BLOCK_ROWS`]-element
    /// sub-blocks, skipping all-zero selection sub-blocks and combining match masks into
    /// `selection` with bitwise AND.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal ALP sub-block loop sharing caller selection, rule, and scratch"
    )]
    fn eval_active_vector_blocks<T: AlpFloat<W>, const W: usize>(
        &mut self,
        stream: &[u8],
        selection: BitsMut<'_>,
        take: u32,
        op: ScalarCompareOp<T>,
        total_order: bool,
        rule: Option<VectorDeltaRule>,
        mut tile: Option<&mut [T::Int; TILE_VALUE_COUNT]>,
        unsorted_scratch: &mut Vec<u32>,
    ) -> Result<(), AlpError> {
        let BitsMut {
            bytes: sel_bytes,
            bit_offset: sel_bit_offset,
        } = selection;
        let sel_base = sel_bit_offset as u32;
        let mut sub_done = 0_u32;
        while sub_done < take {
            let sub_count = (take - sub_done).min(EVAL_BLOCK_ROWS);
            if !any_bit_set(sel_bytes, sel_base + sub_done, sub_count) {
                self.skip(stream, sub_count)?;
                sub_done += sub_count;
                continue;
            }
            let match_mask = self.eval_active_subblock::<T, W>(
                stream,
                sub_count as u16,
                op,
                total_order,
                rule,
                tile.as_deref_mut(),
                unsorted_scratch,
            )?;
            and_bits_in_place(
                BitsMut {
                    bytes: sel_bytes,
                    bit_offset: sel_bit_offset + sub_done as usize,
                },
                Bits {
                    bytes: &match_mask,
                    bit_offset: 0,
                },
                sub_count,
            );
            sub_done += sub_count;
        }
        Ok(())
    }

    /// Evaluates `sub_count` (`1..=256`) elements within the currently loaded ALP vector,
    /// returning a 32-byte LSB-first match mask and advancing the cursor by `sub_count`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal ALP sub-block evaluator forwarding operator, order mode, rule, and scratch"
    )]
    fn eval_active_subblock<T: AlpFloat<W>, const W: usize>(
        &mut self,
        stream: &[u8],
        sub_count: u16,
        op: ScalarCompareOp<T>,
        total_order: bool,
        rule: Option<VectorDeltaRule>,
        tile: Option<&mut [T::Int; TILE_VALUE_COUNT]>,
        unsorted_scratch: &mut Vec<u32>,
    ) -> Result<[u8; 32], AlpError> {
        let count_usize = usize::from(sub_count);
        let in_vector = self.current_in_vector();
        let mut match_mask = [0_u8; 32];

        let Some(delta_rule) = rule else {
            return self.eval_wrapping_for_subblock::<T, W>(
                stream,
                count_usize,
                op,
                total_order,
                unsorted_scratch,
            );
        };

        let Some(active) = self.active.as_mut() else {
            return Err(AlpError::UnexpectedEof);
        };
        let packed_start = active.packed_start as usize;
        let pos_start = active.exceptions_pos_start as usize;
        if pos_start > stream.len() || packed_start > pos_start {
            return Err(AlpError::UnexpectedEof);
        }
        let packed = &stream[packed_start..pos_start];
        let bit_width = active.bit_width;

        match delta_rule {
            VectorDeltaRule::AllFalse => {}
            VectorDeltaRule::AllTrue => {
                let byte_count = count_usize.div_ceil(8);
                match_mask[..byte_count].fill(0xFF);
            }
            VectorDeltaRule::InRange { low, high } => {
                if let Some(tile) = tile {
                    eval_delta_tiles::<T, W>(
                        packed,
                        bit_width,
                        in_vector,
                        count_usize,
                        tile,
                        low,
                        high,
                        false,
                        &mut match_mask,
                    );
                }
            }
            VectorDeltaRule::OutsideRange { low, high } => {
                if let Some(tile) = tile {
                    eval_delta_tiles::<T, W>(
                        packed,
                        bit_width,
                        in_vector,
                        count_usize,
                        tile,
                        low,
                        high,
                        true,
                        &mut match_mask,
                    );
                }
            }
        }

        if active.num_exceptions > 0 {
            eval_patch_exceptions::<T, W>(
                stream,
                in_vector,
                count_usize,
                op,
                total_order,
                active,
                unsorted_scratch,
                &mut match_mask,
            )?;
        }

        self.consume_active(sub_count);
        Ok(match_mask)
    }

    /// Cold fallback for the rare wrapping-FOR case where signed FOR addition wraps
    /// across `0..=max_delta`: decodes just this sub-block and evaluates in float space.
    #[cold]
    #[inline(never)]
    fn eval_wrapping_for_subblock<T: AlpFloat<W>, const W: usize>(
        &mut self,
        stream: &[u8],
        count_usize: usize,
        op: ScalarCompareOp<T>,
        total_order: bool,
        unsorted_scratch: &mut Vec<u32>,
    ) -> Result<[u8; 32], AlpError> {
        let mut decoded_buf = [[0_u8; W]; EVAL_BLOCK_ROWS as usize];
        let mut match_mask = [0_u8; 32];
        let dst_bytes = decoded_buf[..count_usize].as_flattened_mut();
        self.decode_typed::<T, W>(stream, dst_bytes, unsorted_scratch)?;
        let mut offset = 0_usize;
        while offset < count_usize {
            let octet = (count_usize - offset).min(8);
            let mut byte = 0_u8;
            for bit in 0..octet {
                let value = T::from_le_bytes(decoded_buf[offset + bit]);
                byte |= u8::from(eval_alp_op(op, value, total_order)) << bit;
            }
            match_mask[offset >> 3] = byte;
            offset += octet;
        }
        Ok(match_mask)
    }

    /// Decodes `dst.len() / value_size` values from `stream` into `dst` as little-endian
    /// IEEE-754 bytes.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` is not a multiple of [`AlpValueType::value_size`].
    ///
    /// # Errors
    ///
    /// Returns [`AlpError`] if fewer values remain than `dst` asks for, or if a vector
    /// reached by this call is malformed.
    pub(crate) fn decode(
        &mut self,
        stream: &[u8],
        dst: &mut [u8],
        unsorted_scratch: &mut Vec<u32>,
    ) -> Result<(), AlpError> {
        match self.value_type {
            AlpValueType::Float => self.decode_typed::<f32, 4>(stream, dst, unsorted_scratch),
            AlpValueType::Double => self.decode_typed::<f64, 8>(stream, dst, unsorted_scratch),
        }
    }

    /// Type-specialized decode loop for `f32` (`W = 4`) or `f64` (`W = 8`).
    fn decode_typed<T: AlpFloat<W>, const W: usize>(
        &mut self,
        stream: &[u8],
        dst: &mut [u8],
        unsorted_scratch: &mut Vec<u32>,
    ) -> Result<(), AlpError> {
        let (dst_chunks, rem) = dst.as_chunks_mut::<W>();
        assert_eq!(rem.len(), 0);
        let count_usize = dst_chunks.len();
        if count_usize == 0 {
            return Ok(());
        }
        let remaining = self.num_elements - self.elements_read;
        let count = match u32::try_from(count_usize) {
            Ok(count) if count <= remaining => count,
            Ok(_) | Err(_) => {
                return Err(AlpError::ValueCount {
                    value_count: self.num_elements,
                    read: u64::from(self.elements_read) + count_usize as u64,
                });
            }
        };

        let mut written_values = 0_u32;
        // Bounded: every iteration decodes at least 1 value and advances `written_values`.
        while written_values < count {
            let vector_left = match self.active {
                Some(active) => active.vector_left.get(),
                None => self.load_current_vector(stream)?.vector_left.get(),
            };
            // At most `vector_left`, so a count past `u16::MAX` takes all of it.
            let take = u16::try_from(count - written_values)
                .map_or(vector_left, |left| left.min(vector_left));
            let in_vector = self.current_in_vector();
            let dst_start = written_values as usize;
            let out = &mut dst_chunks[dst_start..dst_start + usize::from(take)];
            self.decode_from_current_vector::<T, W>(
                stream,
                in_vector,
                take,
                out,
                unsorted_scratch,
            )?;

            self.consume_active(take);
            written_values += u32::from(take);
        }
        Ok(())
    }

    /// Passes over `count` values of `stream` without decoding them.
    ///
    /// Multi-vector skips jump directly via the page's offset table in O(1); intra-vector
    /// skips advance the cursor in O(1) without unpacking.
    ///
    /// # Errors
    ///
    /// Returns [`AlpError`] if fewer than `count` values remain, or if the landing
    /// vector's offset in the offset table is invalid or out of bounds.
    pub(crate) fn skip(&mut self, stream: &[u8], count: u32) -> Result<(), AlpError> {
        if count == 0 {
            return Ok(());
        }
        let remaining = self.num_elements - self.elements_read;
        if count > remaining {
            return Err(AlpError::ValueCount {
                value_count: self.num_elements,
                read: u64::from(self.elements_read) + u64::from(count),
            });
        }
        if let Some(active) = &mut self.active
            && let Ok(count_in_vector) = u16::try_from(count)
            && count_in_vector <= active.vector_left.get()
        {
            active.exceptions.invalidate_cursor();
            self.consume_active(count_in_vector);
            return Ok(());
        }

        let Some(body) = stream.get(ALP_HEADER_SIZE..) else {
            return Err(AlpError::UnexpectedEof);
        };
        let target = self.elements_read + count;
        if target == self.num_elements {
            let Ok(body_len) = u32::try_from(body.len()) else {
                return Err(AlpError::StreamTooLarge);
            };
            self.elements_read = target;
            self.active = None;
            self.expected_vector_offset = body_len;
            return Ok(());
        }

        let log_vs = self.log_vector_size();
        let next_unparsed_vector =
            (self.elements_read >> log_vs) + u32::from(self.active.is_some());
        let landing_vector = target >> log_vs;
        let landing_offset = read_vector_offset(body, landing_vector)?;
        let offsets_size = self.vector_count * 4;
        if landing_offset < offsets_size || landing_offset as usize > body.len() {
            return Err(AlpError::InvalidVectorOffset {
                vector_index: landing_vector,
                offset: landing_offset,
            });
        }
        debug_assert!(landing_vector >= next_unparsed_vector);
        if landing_vector == next_unparsed_vector {
            if landing_offset != self.expected_vector_offset {
                return Err(AlpError::InvalidVectorOffset {
                    vector_index: landing_vector,
                    offset: landing_offset,
                });
            }
        } else {
            // Each skipped vector holds at least a vector header (`9` or `13` bytes), so
            // the landing offset must advance monotonically past every skipped vector.
            let skipped_vectors = landing_vector - next_unparsed_vector;
            let min_landing_offset = u64::from(self.expected_vector_offset)
                + u64::from(skipped_vectors) * u64::from(self.value_type.vector_header_size());
            if u64::from(landing_offset) < min_landing_offset {
                return Err(AlpError::InvalidVectorOffset {
                    vector_index: landing_vector,
                    offset: landing_offset,
                });
            }
        }
        self.elements_read = target;
        self.active = None;
        self.expected_vector_offset = landing_offset;
        Ok(())
    }

    /// Vector-local index (`0..vector_size`) of the next element to read.
    #[inline]
    fn current_in_vector(&self) -> u16 {
        // The low `log_vector_size` bits, at most `ALP_LOG_VECTOR_SIZE_MAX` (15): all in
        // the low half, so masking that half first loses nothing.
        let mask = (1_u16 << self.log_vector_size()) - 1;
        ((self.elements_read & 0xFFFF) as u16) & mask
    }

    /// Parses and validates the vector containing `self.elements_read`, caching its
    /// offsets and metadata in `self`.
    fn load_current_vector(&mut self, stream: &[u8]) -> Result<ActiveVector, AlpError> {
        let Some(body) = stream.get(ALP_HEADER_SIZE..) else {
            return Err(AlpError::UnexpectedEof);
        };
        let Ok(body_len) = u32::try_from(body.len()) else {
            return Err(AlpError::StreamTooLarge);
        };
        let log_vs = self.log_vector_size();
        let vector_index = self.elements_read >> log_vs;
        debug_assert!(vector_index < self.vector_count);

        let start = read_vector_offset(body, vector_index)?;
        if start != self.expected_vector_offset {
            return Err(AlpError::InvalidVectorOffset {
                vector_index,
                offset: start,
            });
        }
        let end = if vector_index + 1 < self.vector_count {
            read_vector_offset(body, vector_index + 1)?
        } else {
            body_len
        };
        if end < start || end > body_len {
            return Err(AlpError::InvalidVectorOffset {
                vector_index: vector_index + 1,
                offset: end,
            });
        }

        // At most `2^ALP_LOG_VECTOR_SIZE_MAX`, which fits a `u16`.
        let vector_size = 1_u16 << log_vs;
        let vector_start_elem = vector_index << log_vs;
        // The elements left past a `u16` fill the whole vector.
        let vector_len = u16::try_from(self.num_elements - vector_start_elem)
            .map_or(vector_size, |left| left.min(vector_size));
        debug_assert_ne!(vector_len, 0);

        let vector_bytes = &body[start as usize..end as usize];
        let parsed = parse_vector_header(vector_bytes, self.value_type, vector_len)?;

        // Every offset is within the stream, which `new` held to a `u32`.
        let packed_start = ALP_HEADER_SIZE as u32 + start + parsed.header_size;
        let exceptions_pos_start = packed_start + parsed.packed_size;
        let exceptions_val_start = exceptions_pos_start + parsed.positions_size;

        let in_vector = self.current_in_vector();
        debug_assert!(in_vector < vector_len);
        let Some(vector_left) = NonZeroU16::new(vector_len - in_vector) else {
            return Err(AlpError::UnexpectedEof);
        };

        self.expected_vector_offset = end;
        let active = ActiveVector {
            packed_start,
            exceptions_pos_start,
            exceptions_val_start,
            frame_of_reference: parsed.frame_of_reference,
            vector_left,
            num_exceptions: parsed.num_exceptions,
            exceptions: if parsed.exceptions_sorted {
                if in_vector == 0 {
                    ExceptionState::SortedAt(0)
                } else {
                    ExceptionState::SortedNeedsSearch
                }
            } else {
                ExceptionState::UnsortedPending
            },
            exponent: parsed.exponent,
            factor: parsed.factor,
            bit_width: parsed.bit_width,
        };
        self.active = Some(active);
        Ok(active)
    }

    /// Decodes `count` values starting at vector-local index `in_vector` from the active
    /// vector in `stream` into `dst`, then patches any exceptions landing in
    /// `in_vector..in_vector + count`.
    fn decode_from_current_vector<T: AlpFloat<W>, const W: usize>(
        &mut self,
        stream: &[u8],
        in_vector: u16,
        count: u16,
        dst: &mut [[u8; W]],
        unsorted_scratch: &mut Vec<u32>,
    ) -> Result<(), AlpError> {
        let Some(active) = self.active.as_mut() else {
            return Err(AlpError::UnexpectedEof);
        };
        let packed_start = active.packed_start as usize;
        let pos_start = active.exceptions_pos_start as usize;
        let val_start = active.exceptions_val_start as usize;
        let val_end = val_start + usize::from(active.num_exceptions) * W;
        // Guard against a caller passing a shorter slice than `new` / `load_current_vector`
        // validated.
        if val_end > stream.len() || packed_start > pos_start || pos_start > val_start {
            return Err(AlpError::UnexpectedEof);
        }
        let packed = &stream[packed_start..pos_start];
        let exc_positions = &stream[pos_start..val_start];
        let exc_values = &stream[val_start..val_end];

        debug_assert_eq!(dst.len(), usize::from(count));
        decode_range::<T, W>(packed, active, in_vector, dst);
        if active.num_exceptions > 0 {
            patch_exceptions::<W>(
                exc_positions,
                exc_values,
                in_vector,
                active,
                unsorted_scratch,
                dst,
            );
        }
        Ok(())
    }
}

/// Validated metadata and section sizes for one ALP vector.
struct ParsedVectorHeader {
    frame_of_reference: u64,
    header_size: u32,
    packed_size: u32,
    positions_size: u32,
    num_exceptions: u16,
    exponent: u8,
    factor: u8,
    bit_width: u8,
    exceptions_sorted: bool,
}

/// Parses and validates a single ALP vector's `AlpInfo`, `ForInfo`, exact byte length,
/// and exception positions against `vector_len`.
fn parse_vector_header(
    vector_bytes: &[u8],
    value_type: AlpValueType,
    vector_len: u16,
) -> Result<ParsedVectorHeader, AlpError> {
    let header_size = value_type.vector_header_size();
    if vector_bytes.len() < header_size as usize {
        return Err(AlpError::UnexpectedEof);
    }

    let exponent = vector_bytes[0];
    let exponent_max = value_type.exponent_max();
    if exponent > exponent_max {
        return Err(AlpError::InvalidExponent {
            exponent,
            exponent_max,
        });
    }
    let factor = vector_bytes[1];
    if factor > exponent {
        return Err(AlpError::InvalidFactor { factor, exponent });
    }
    let num_exceptions = u16::from_le_bytes([vector_bytes[2], vector_bytes[3]]);
    if num_exceptions > vector_len {
        return Err(AlpError::TooManyExceptions {
            exception_count: num_exceptions,
            vector_len,
        });
    }

    let (frame_of_reference, bit_width) = match value_type {
        AlpValueType::Float => {
            let for_bits = u32::from_le_bytes([
                vector_bytes[4],
                vector_bytes[5],
                vector_bytes[6],
                vector_bytes[7],
            ]);
            (u64::from(for_bits), vector_bytes[8])
        }
        AlpValueType::Double => {
            let for_bits = u64::from_le_bytes([
                vector_bytes[4],
                vector_bytes[5],
                vector_bytes[6],
                vector_bytes[7],
                vector_bytes[8],
                vector_bytes[9],
                vector_bytes[10],
                vector_bytes[11],
            ]);
            (for_bits, vector_bytes[12])
        }
    };
    let bit_width_max = value_type.bit_width_max();
    if bit_width > bit_width_max {
        return Err(AlpError::InvalidBitWidth {
            bit_width,
            bit_width_max,
        });
    }

    // Bounded: `vector_len <= 32768`, `bit_width <= 64`, `num_exceptions <= 32768`,
    // so none of these products or sums can overflow `u32`.
    let packed_size = (u32::from(vector_len) * u32::from(bit_width)).div_ceil(8);
    let positions_size = u32::from(num_exceptions) * 2;
    let values_size = u32::from(num_exceptions) * value_type.value_size() as u32;
    let expected_size = header_size + packed_size + positions_size + values_size;
    if vector_bytes.len() != expected_size as usize {
        return Err(AlpError::VectorSizeMismatch {
            expected: expected_size,
            // Part of a stream `AlpDecoder::new` held to a `u32`.
            found: vector_bytes.len() as u32,
        });
    }

    let positions_offset = (header_size + packed_size) as usize;
    let positions_bytes =
        &vector_bytes[positions_offset..positions_offset + positions_size as usize];
    let (pos_chunks, _) = positions_bytes.as_chunks::<2>();
    let exceptions_sorted = validate_exception_positions(pos_chunks, vector_len)?;

    Ok(ParsedVectorHeader {
        frame_of_reference,
        header_size,
        packed_size,
        positions_size,
        num_exceptions,
        exponent,
        factor,
        bit_width,
        exceptions_sorted,
    })
}

/// Reads the `u32` little-endian vector offset at `vector_index` from `body` (the section
/// bytes immediately following the 7-byte ALP header).
#[inline]
fn read_vector_offset(body: &[u8], vector_index: u32) -> Result<u32, AlpError> {
    let start = vector_index as usize * 4;
    let Some(bytes) = body.get(start..start + 4) else {
        return Err(AlpError::UnexpectedEof);
    };
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// IEEE-754 float type supported by Parquet `ALP`: `f32` (`FLOAT`) or `f64` (`DOUBLE`).
trait AlpFloat<const W: usize>: Copy + PartialOrd {
    type Int: Copy + Default;

    fn for_bits_from_u64(bits: u64) -> Self::Int;
    fn scale0(factor: u8) -> Self;
    fn scale1(exponent: u8) -> Self;
    fn max_delta(bit_width: u8) -> u64;
    fn is_monotonic(frame_of_reference: u64, max_delta: u64) -> bool;
    fn decode_value(delta: u64, active: ActiveVector) -> Self;
    fn from_le_bytes(bytes: [u8; W]) -> Self;
    fn is_nan(self) -> bool;
    fn cmp_total(self, other: Self) -> Ordering;
    fn approx_delta(target: Self, active: ActiveVector, max_delta: u64) -> Option<u64>;
    fn eval_delta_range(deltas: &[Self::Int], low: u64, high: u64, invert: bool, out: &mut [u8]);
    fn decode_scalar(delta: Self::Int, for_bits: Self::Int, scale0: Self, scale1: Self) -> [u8; W];
    fn unpack_alp_groups(
        src: &[u8],
        dst: &mut [u8],
        bit_width: u8,
        for_bits: Self::Int,
        scale0: Self,
        scale1: Self,
    );
    fn unpack_groups(src: &[u8], dst: &mut [Self::Int], bit_width: u8);
    fn unpack_group_padded(src: &[u8], bit_width: u8) -> [Self::Int; GROUP_VALUE_COUNT];
}

/// Evaluates `low <= delta <= high` (optionally inverted) across a delta slice into an
/// LSB-first bitmask byte slice.
///
/// Kept out of line as a pure leaf SIMD loop so `eval_delta_tiles` holds no vector
/// constants live across `unpack_groups` calls.
#[inline(never)]
fn eval_delta_range_impl<I: Copy + Ord>(
    deltas: &[I],
    lo: I,
    span: I,
    wrapping_sub: impl Fn(I, I) -> I,
    invert: bool,
    out: &mut [u8],
) {
    let flip = if invert { 0xFF_u8 } else { 0_u8 };
    let (octets, tail) = deltas.as_chunks::<8>();
    for (dst, o) in out.iter_mut().zip(octets) {
        let b = u8::from(wrapping_sub(o[0], lo) <= span)
            | (u8::from(wrapping_sub(o[1], lo) <= span) << 1)
            | (u8::from(wrapping_sub(o[2], lo) <= span) << 2)
            | (u8::from(wrapping_sub(o[3], lo) <= span) << 3)
            | (u8::from(wrapping_sub(o[4], lo) <= span) << 4)
            | (u8::from(wrapping_sub(o[5], lo) <= span) << 5)
            | (u8::from(wrapping_sub(o[6], lo) <= span) << 6)
            | (u8::from(wrapping_sub(o[7], lo) <= span) << 7);
        *dst = b ^ flip;
    }
    if !tail.is_empty() {
        let mut b = 0_u8;
        for (bit, &d) in tail.iter().enumerate() {
            let matched = (wrapping_sub(d, lo) <= span) ^ invert;
            b |= u8::from(matched) << bit;
        }
        out[octets.len()] = b;
    }
}

/// Shared scalar decode and byte-conversion methods for `AlpFloat` (`f32` and `f64`).
macro_rules! impl_alp_float_scalar_methods {
    ($int:ty, $width:literal) => {
        #[inline]
        fn decode_value(delta: u64, active: ActiveVector) -> Self {
            let for_bits = Self::for_bits_from_u64(active.frame_of_reference);
            let encoded = Self::for_bits_from_u64(delta)
                .wrapping_add(for_bits)
                .cast_signed();
            let scale1 = Self::scale1(active.exponent);
            #[expect(
                clippy::cast_precision_loss,
                reason = "ALP normative decode converts signed integer to IEEE-754 float"
            )]
            if active.factor == 0 {
                (encoded as Self) * scale1
            } else {
                ((encoded as Self) * Self::scale0(active.factor)) * scale1
            }
        }

        #[inline]
        fn from_le_bytes(bytes: [u8; $width]) -> Self {
            Self::from_le_bytes(bytes)
        }

        #[inline]
        fn is_nan(self) -> bool {
            Self::is_nan(self)
        }

        #[inline]
        fn cmp_total(self, other: Self) -> Ordering {
            Self::total_cmp(&self, &other)
        }

        #[inline]
        fn eval_delta_range(deltas: &[$int], low: u64, high: u64, invert: bool, out: &mut [u8]) {
            eval_delta_range_impl(
                deltas,
                Self::for_bits_from_u64(low),
                Self::for_bits_from_u64(high - low),
                <$int>::wrapping_sub,
                invert,
                out,
            );
        }

        #[inline]
        fn decode_scalar(delta: $int, for_bits: $int, scale0: Self, scale1: Self) -> [u8; $width] {
            let encoded = delta.wrapping_add(for_bits).cast_signed();
            #[expect(
                clippy::cast_precision_loss,
                reason = "ALP normative decode converts signed integer to IEEE-754 float"
            )]
            let value = ((encoded as Self) * scale0) * scale1;
            value.to_le_bytes()
        }

        #[inline]
        fn unpack_group_padded(src: &[u8], bit_width: u8) -> [$int; GROUP_VALUE_COUNT] {
            unpack_group_padded(src, bit_width)
        }
    };
}

impl AlpFloat<4> for f32 {
    type Int = u32;

    #[inline]
    fn for_bits_from_u64(bits: u64) -> u32 {
        // A `FLOAT` vector's frame of reference was read as a `u32` and zero-extended.
        (bits & 0xFFFF_FFFF) as u32
    }

    #[inline]
    fn scale0(factor: u8) -> Self {
        POW10_F32[usize::from(factor)]
    }

    #[inline]
    fn scale1(exponent: u8) -> Self {
        NEG_POW10_F32[usize::from(exponent)]
    }

    #[inline]
    fn max_delta(bit_width: u8) -> u64 {
        if bit_width == 32 {
            u64::from(u32::MAX)
        } else {
            (1_u64 << bit_width) - 1
        }
    }

    #[inline]
    fn is_monotonic(frame_of_reference: u64, max_delta: u64) -> bool {
        let for_signed = (frame_of_reference as u32).cast_signed();
        for_signed.checked_add_unsigned(max_delta as u32).is_some()
    }

    #[inline]
    fn approx_delta(target: Self, active: ActiveVector, max_delta: u64) -> Option<u64> {
        if !target.is_finite() {
            return None;
        }
        let inv_scale = POW10_F32[usize::from(active.exponent - active.factor)];
        let approx = f64::from(target) * f64::from(inv_scale);
        let for_signed = (active.frame_of_reference as u32).cast_signed();
        let diff = (approx.round() - f64::from(for_signed)).clamp(0.0, f64::from(max_delta as u32));
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped into 0..=max_delta (<= u32::MAX)"
        )]
        Some(diff as u64)
    }

    #[inline]
    fn unpack_alp_groups(
        src: &[u8],
        dst: &mut [u8],
        bit_width: u8,
        for_bits: u32,
        scale0: Self,
        scale1: Self,
    ) {
        unpack_alp_f32_groups(src, dst, bit_width, for_bits, scale0, scale1);
    }

    #[inline]
    fn unpack_groups(src: &[u8], dst: &mut [u32], bit_width: u8) {
        unpack_groups_u32(src, dst, bit_width);
    }

    impl_alp_float_scalar_methods!(u32, 4);
}

impl AlpFloat<8> for f64 {
    type Int = u64;

    #[inline]
    fn for_bits_from_u64(bits: u64) -> u64 {
        bits
    }

    #[inline]
    fn scale0(factor: u8) -> Self {
        POW10_F64[usize::from(factor)]
    }

    #[inline]
    fn scale1(exponent: u8) -> Self {
        NEG_POW10_F64[usize::from(exponent)]
    }

    #[inline]
    fn max_delta(bit_width: u8) -> u64 {
        if bit_width == 64 {
            u64::MAX
        } else {
            (1_u64 << bit_width) - 1
        }
    }

    #[inline]
    fn is_monotonic(frame_of_reference: u64, max_delta: u64) -> bool {
        let for_signed = frame_of_reference.cast_signed();
        for_signed.checked_add_unsigned(max_delta).is_some()
    }

    #[inline]
    fn approx_delta(target: Self, active: ActiveVector, max_delta: u64) -> Option<u64> {
        if !target.is_finite() {
            return None;
        }
        let inv_scale = POW10_F64[usize::from(active.exponent - active.factor)];
        let approx = target * inv_scale;
        if !approx.is_finite() {
            return None;
        }
        let for_signed = active.frame_of_reference.cast_signed();
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "heuristic initial guess verified against exact forward decode"
        )]
        let diff = (approx.round() - (for_signed as Self)).clamp(0.0, max_delta as Self) as u64;
        Some(diff.min(max_delta))
    }

    #[inline]
    fn unpack_alp_groups(
        src: &[u8],
        dst: &mut [u8],
        bit_width: u8,
        for_bits: u64,
        scale0: Self,
        scale1: Self,
    ) {
        unpack_alp_f64_groups(src, dst, bit_width, for_bits, scale0, scale1);
    }

    #[inline]
    fn unpack_groups(src: &[u8], dst: &mut [u64], bit_width: u8) {
        unpack_groups_u64(src, dst, bit_width);
    }

    impl_alp_float_scalar_methods!(u64, 8);
}

// ---------------------------------------------------------------------------------------
// Layer 2 SIMD ALP sinks over Layer 1 `drive_packed_u32` / `drive_packed_u64`

struct AlpF32Factory<const HAS_FACTOR: bool> {
    base: u32,
    scale0: f32,
    scale1: f32,
}

struct AlpF32Sink<S: Simd, const HAS_FACTOR: bool> {
    base: u32x4<S>,
    scale0: f32x4<S>,
    scale1: f32x4<S>,
}

impl<S: Simd, const HAS_FACTOR: bool> PackedU32Sink<S> for AlpF32Sink<S, HAS_FACTOR> {
    type Group = [u8; 32];
    type State = ();

    #[inline(always)]
    fn emit_u32x4_pair(&mut self, simd: S, dst: &mut [u8; 32], lo: u32x4<S>, hi: u32x4<S>) {
        let f_lo = simd.cvt_f32_i32x4((lo + self.base).bitcast::<i32x4<S>>());
        let f_hi = simd.cvt_f32_i32x4((hi + self.base).bitcast::<i32x4<S>>());
        let (out_lo, out_hi) = if HAS_FACTOR {
            (
                (f_lo * self.scale0) * self.scale1,
                (f_hi * self.scale0) * self.scale1,
            )
        } else {
            (f_lo * self.scale1, f_hi * self.scale1)
        };
        out_lo.bitcast::<u8x16<S>>().store_slice(&mut dst[0..16]);
        out_hi.bitcast::<u8x16<S>>().store_slice(&mut dst[16..32]);
    }

    #[inline(always)]
    fn finish_simd(self, _simd: S) {}
}

impl<const HAS_FACTOR: bool> PackedU32SinkFactory for AlpF32Factory<HAS_FACTOR> {
    type Group = [u8; 32];
    type State = ();
    type Sink<S: Simd> = AlpF32Sink<S, HAS_FACTOR>;
    type Output = ();

    #[inline(always)]
    fn create<S: Simd>(&self, simd: S) -> Self::Sink<S> {
        AlpF32Sink {
            base: u32x4::splat(simd, self.base),
            scale0: f32x4::splat(simd, self.scale0),
            scale1: f32x4::splat(simd, self.scale1),
        }
    }

    #[inline(always)]
    fn apply_simd(&mut self, (): ()) {}

    #[inline(always)]
    fn emit_scalar_group(&mut self, dst: &mut [u8; 32], values: [u32; 8]) {
        let (lanes, _) = dst.as_chunks_mut::<4>();
        for (slot, delta) in lanes.iter_mut().zip(values) {
            let encoded = delta.wrapping_add(self.base).cast_signed();
            #[expect(
                clippy::cast_precision_loss,
                reason = "ALP normative decode converts signed integer to IEEE-754 float"
            )]
            let value = if HAS_FACTOR {
                ((encoded as f32) * self.scale0) * self.scale1
            } else {
                (encoded as f32) * self.scale1
            };
            *slot = value.to_le_bytes();
        }
    }

    #[inline(always)]
    fn finish(self) {}
}

fn unpack_alp_f32_groups(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    base: u32,
    scale0: f32,
    scale1: f32,
) {
    assert!(dst.len().is_multiple_of(32));
    let (dst_groups, _) = dst.as_chunks_mut::<32>();
    if scale0.to_bits() == 1.0_f32.to_bits() {
        drive_packed_u32(
            src,
            dst_groups,
            bit_width,
            AlpF32Factory::<false> {
                base,
                scale0,
                scale1,
            },
        );
    } else {
        drive_packed_u32(
            src,
            dst_groups,
            bit_width,
            AlpF32Factory::<true> {
                base,
                scale0,
                scale1,
            },
        );
    }
}

struct AlpF64Factory<const HAS_FACTOR: bool> {
    base: u64,
    scale0: f64,
    scale1: f64,
}

struct AlpF64Sink<S: Simd, const HAS_FACTOR: bool> {
    base: u64x2<S>,
    scale0: f64x2<S>,
    scale1: f64x2<S>,
}

impl<S: Simd, const HAS_FACTOR: bool> PackedU64Sink<S> for AlpF64Sink<S, HAS_FACTOR> {
    type Group = [u8; 64];
    type State = ();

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
        let f0 = simd.cvt_f64_i64x2((p0 + self.base).bitcast::<i64x2<S>>());
        let f1 = simd.cvt_f64_i64x2((p1 + self.base).bitcast::<i64x2<S>>());
        let f2 = simd.cvt_f64_i64x2((p2 + self.base).bitcast::<i64x2<S>>());
        let f3 = simd.cvt_f64_i64x2((p3 + self.base).bitcast::<i64x2<S>>());
        let (o0, o1, o2, o3) = if HAS_FACTOR {
            (
                (f0 * self.scale0) * self.scale1,
                (f1 * self.scale0) * self.scale1,
                (f2 * self.scale0) * self.scale1,
                (f3 * self.scale0) * self.scale1,
            )
        } else {
            (
                f0 * self.scale1,
                f1 * self.scale1,
                f2 * self.scale1,
                f3 * self.scale1,
            )
        };
        o0.bitcast::<u8x16<S>>().store_slice(&mut dst[0..16]);
        o1.bitcast::<u8x16<S>>().store_slice(&mut dst[16..32]);
        o2.bitcast::<u8x16<S>>().store_slice(&mut dst[32..48]);
        o3.bitcast::<u8x16<S>>().store_slice(&mut dst[48..64]);
    }

    #[inline(always)]
    fn finish_simd(self, _simd: S) {}
}

impl<const HAS_FACTOR: bool> PackedU64SinkFactory for AlpF64Factory<HAS_FACTOR> {
    type Group = [u8; 64];
    type State = ();
    type Sink<S: Simd> = AlpF64Sink<S, HAS_FACTOR>;
    type Output = ();

    #[inline(always)]
    fn create<S: Simd>(&self, simd: S) -> Self::Sink<S> {
        AlpF64Sink {
            base: u64x2::splat(simd, self.base),
            scale0: f64x2::splat(simd, self.scale0),
            scale1: f64x2::splat(simd, self.scale1),
        }
    }

    #[inline(always)]
    fn apply_simd(&mut self, (): ()) {}

    #[inline(always)]
    fn emit_scalar_group(&mut self, dst: &mut [u8; 64], values: [u64; 8]) {
        let (lanes, _) = dst.as_chunks_mut::<8>();
        for (slot, delta) in lanes.iter_mut().zip(values) {
            let encoded = delta.wrapping_add(self.base).cast_signed();
            #[expect(
                clippy::cast_precision_loss,
                reason = "ALP normative decode converts signed integer to IEEE-754 float"
            )]
            let value = if HAS_FACTOR {
                ((encoded as f64) * self.scale0) * self.scale1
            } else {
                (encoded as f64) * self.scale1
            };
            *slot = value.to_le_bytes();
        }
    }

    #[inline(always)]
    fn finish(self) {}
}

fn unpack_alp_f64_groups(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    base: u64,
    scale0: f64,
    scale1: f64,
) {
    assert!(dst.len().is_multiple_of(64));
    let (dst_groups, _) = dst.as_chunks_mut::<64>();
    if scale0.to_bits() == 1.0_f64.to_bits() {
        drive_packed_u64(
            src,
            dst_groups,
            bit_width,
            AlpF64Factory::<false> {
                base,
                scale0,
                scale1,
            },
        );
    } else {
        drive_packed_u64(
            src,
            dst_groups,
            bit_width,
            AlpF64Factory::<true> {
                base,
                scale0,
                scale1,
            },
        );
    }
}

#[inline]
fn eval_alp_op<T: AlpFloat<W>, const W: usize>(
    op: ScalarCompareOp<T>,
    value: T,
    total_order: bool,
) -> bool {
    if total_order {
        op.eval_by(value, T::cmp_total)
    } else {
        op.eval(value)
    }
}

/// Resolves `op` over a vector's non-exception deltas `0..=max_delta` into a
/// [`VectorDeltaRule`], or `None` when signed FOR addition can wrap across `0..=max_delta`.
#[inline(never)]
fn resolve_delta_rule<T: AlpFloat<W>, const W: usize>(
    active: ActiveVector,
    op: ScalarCompareOp<T>,
    total_order: bool,
) -> Option<VectorDeltaRule> {
    if !total_order {
        // IEEE-754 / SQL NaN targets: `!= NaN` is always true for every finite delta;
        // all other comparisons with a NaN bound are always false.
        match op {
            ScalarCompareOp::NotEq(target) if target.is_nan() => {
                return Some(VectorDeltaRule::AllTrue);
            }
            ScalarCompareOp::Eq(target)
            | ScalarCompareOp::Lt(target)
            | ScalarCompareOp::LtEq(target)
            | ScalarCompareOp::Gt(target)
            | ScalarCompareOp::GtEq(target)
                if target.is_nan() =>
            {
                return Some(VectorDeltaRule::AllFalse);
            }
            ScalarCompareOp::Between { low, high } if low.is_nan() || high.is_nan() => {
                return Some(VectorDeltaRule::AllFalse);
            }
            _ => {}
        }
    }
    if active.bit_width == 0 {
        let value = T::decode_value(0, active);
        return Some(if eval_alp_op(op, value, total_order) {
            VectorDeltaRule::AllTrue
        } else {
            VectorDeltaRule::AllFalse
        });
    }
    let max_delta = T::max_delta(active.bit_width);
    if !T::is_monotonic(active.frame_of_reference, max_delta) {
        return None;
    }
    Some(resolve_monotonic_rule::<T, W>(
        active,
        max_delta,
        op,
        total_order,
    ))
}

/// Finds the smallest `delta` in `0..=max_delta` for which `predicate(delta)` holds,
/// probing an optional `O(1)` analytic `guess` (±1) before falling back to binary search.
#[inline]
fn first_delta_near(
    max_delta: u64,
    guess: Option<u64>,
    predicate: impl Fn(u64) -> bool,
) -> Option<u64> {
    if !predicate(max_delta) {
        return None;
    }
    if predicate(0) {
        return Some(0);
    }
    if let Some(g) = guess
        && g > 0
        && g <= max_delta
    {
        if predicate(g) {
            if !predicate(g - 1) {
                return Some(g);
            }
            if g >= 2 && !predicate(g - 2) {
                return Some(g - 1);
            }
        } else if g < max_delta && predicate(g + 1) {
            return Some(g + 1);
        }
    }
    let mut lo = 0_u64;
    let mut hi = max_delta;
    while hi - lo > 1 {
        let mid = lo + ((hi - lo) >> 1);
        if predicate(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(hi)
}

#[inline]
fn alp_ge<T: AlpFloat<W>, const W: usize>(a: T, b: T, total_order: bool) -> bool {
    if total_order {
        T::cmp_total(a, b) != Ordering::Less
    } else {
        a >= b
    }
}

#[inline]
fn alp_gt<T: AlpFloat<W>, const W: usize>(a: T, b: T, total_order: bool) -> bool {
    if total_order {
        T::cmp_total(a, b) == Ordering::Greater
    } else {
        a > b
    }
}

#[inline]
fn alp_eq<T: AlpFloat<W>, const W: usize>(a: T, b: T, total_order: bool) -> bool {
    if total_order {
        T::cmp_total(a, b) == Ordering::Equal
    } else {
        a == b
    }
}

#[inline]
const fn delta_range_rule(low: u64, high: u64, max_delta: u64) -> VectorDeltaRule {
    if low > high {
        VectorDeltaRule::AllFalse
    } else if low == 0 && high == max_delta {
        VectorDeltaRule::AllTrue
    } else {
        VectorDeltaRule::InRange { low, high }
    }
}

/// Resolves a [`ScalarCompareOp`] over a monotonic ALP vector (`0..=max_delta`) into an
/// exact integer-space [`VectorDeltaRule`].
fn resolve_monotonic_rule<T: AlpFloat<W>, const W: usize>(
    active: ActiveVector,
    max_delta: u64,
    op: ScalarCompareOp<T>,
    total_order: bool,
) -> VectorDeltaRule {
    let decode = |d: u64| T::decode_value(d, active);
    let lower_bound = |t: T| {
        first_delta_near(max_delta, T::approx_delta(t, active, max_delta), |d| {
            alp_ge(decode(d), t, total_order)
        })
    };
    let upper_bound = |t: T| {
        first_delta_near(max_delta, T::approx_delta(t, active, max_delta), |d| {
            alp_gt(decode(d), t, total_order)
        })
    };
    match op {
        ScalarCompareOp::Eq(target) => {
            let Some(low) = lower_bound(target) else {
                return VectorDeltaRule::AllFalse;
            };
            if !alp_eq(decode(low), target, total_order) {
                return VectorDeltaRule::AllFalse;
            }
            let high = first_delta_near(max_delta, Some(low.saturating_add(1)), |d| {
                alp_gt(decode(d), target, total_order)
            })
            .map_or(max_delta, |h| h - 1);
            delta_range_rule(low, high, max_delta)
        }
        ScalarCompareOp::NotEq(target) => {
            match resolve_monotonic_rule::<T, W>(
                active,
                max_delta,
                ScalarCompareOp::Eq(target),
                total_order,
            ) {
                VectorDeltaRule::AllFalse => VectorDeltaRule::AllTrue,
                VectorDeltaRule::AllTrue => VectorDeltaRule::AllFalse,
                VectorDeltaRule::InRange { low, high } => {
                    VectorDeltaRule::OutsideRange { low, high }
                }
                VectorDeltaRule::OutsideRange { low, high } => {
                    VectorDeltaRule::InRange { low, high }
                }
            }
        }
        ScalarCompareOp::Lt(target) => match lower_bound(target) {
            Some(0) => VectorDeltaRule::AllFalse,
            Some(high_excl) => VectorDeltaRule::InRange {
                low: 0,
                high: high_excl - 1,
            },
            None => VectorDeltaRule::AllTrue,
        },
        ScalarCompareOp::LtEq(target) => match upper_bound(target) {
            Some(0) => VectorDeltaRule::AllFalse,
            Some(high_excl) => VectorDeltaRule::InRange {
                low: 0,
                high: high_excl - 1,
            },
            None => VectorDeltaRule::AllTrue,
        },
        ScalarCompareOp::Gt(target) => match upper_bound(target) {
            None => VectorDeltaRule::AllFalse,
            Some(0) => VectorDeltaRule::AllTrue,
            Some(low) => VectorDeltaRule::InRange {
                low,
                high: max_delta,
            },
        },
        ScalarCompareOp::GtEq(target) => match lower_bound(target) {
            None => VectorDeltaRule::AllFalse,
            Some(0) => VectorDeltaRule::AllTrue,
            Some(low) => VectorDeltaRule::InRange {
                low,
                high: max_delta,
            },
        },
        ScalarCompareOp::Between {
            low: lo_f,
            high: hi_f,
        } => {
            if alp_gt(lo_f, hi_f, total_order) {
                return VectorDeltaRule::AllFalse;
            }
            let Some(low) = lower_bound(lo_f) else {
                return VectorDeltaRule::AllFalse;
            };
            let high = match upper_bound(hi_f) {
                Some(0) => return VectorDeltaRule::AllFalse,
                Some(h) => h - 1,
                None => max_delta,
            };
            delta_range_rule(low, high, max_delta)
        }
    }
}

/// Evaluates `low..=high` (or its complement when `invert == true`) over `count`
/// bit-packed deltas starting at `in_vector` in [`TILE_VALUE_COUNT`]-element tiles,
/// writing results into `match_mask`.
#[expect(
    clippy::too_many_arguments,
    reason = "hot-path ALP delta tile evaluator operating on stack buffers"
)]
fn eval_delta_tiles<T: AlpFloat<W>, const W: usize>(
    packed: &[u8],
    bit_width: u8,
    in_vector: u16,
    count: usize,
    tile: &mut [T::Int; TILE_VALUE_COUNT],
    low: u64,
    high: u64,
    invert: bool,
    match_mask: &mut [u8; 32],
) {
    let mut done = 0_usize;
    while done < count {
        let take = (count - done).min(TILE_VALUE_COUNT);
        unpack_deltas_range::<T, W>(
            packed,
            bit_width,
            in_vector + done as u16,
            &mut tile[..take],
        );
        T::eval_delta_range(
            &tile[..take],
            low,
            high,
            invert,
            &mut match_mask[done >> 3..],
        );
        done += take;
    }
}

/// Unpacks one partial 8-value group (`1..=7` elements starting at `lane_start`) into
/// `dst`. Kept cold and out of line so aligned full-group unpacking has no stack staging
/// or `zero_padded_group` calls in the hot loop.
#[cold]
#[inline(never)]
fn unpack_partial_group<T: AlpFloat<W>, const W: usize>(
    packed: &[u8],
    bit_width: u8,
    group_index: usize,
    lane_start: usize,
    dst: &mut [T::Int],
) {
    let byte_start = group_index * usize::from(bit_width);
    let group = T::unpack_group_padded(packed.get(byte_start..).unwrap_or_default(), bit_width);
    dst.copy_from_slice(&group[lane_start..lane_start + dst.len()]);
}

/// Unpacks `dst.len()` raw unsigned deltas starting at vector-local index `in_vector`
/// from `packed` into `dst`.
fn unpack_deltas_range<T: AlpFloat<W>, const W: usize>(
    packed: &[u8],
    bit_width: u8,
    in_vector: u16,
    dst: &mut [T::Int],
) {
    if bit_width == 0 {
        dst.fill(T::Int::default());
        return;
    }
    let bw = usize::from(bit_width);
    let mut idx = usize::from(in_vector);
    let mut written = 0_usize;
    let count = dst.len();

    // Leading partial 8-value group when starting inside a group.
    let lane_start = idx & 7;
    if lane_start != 0 {
        let take = (GROUP_VALUE_COUNT - lane_start).min(count);
        unpack_partial_group::<T, W>(packed, bit_width, idx / 8, lane_start, &mut dst[..take]);
        idx += take;
        written += take;
    }

    // Aligned full 8-value groups.
    let full_count = (count - written) & !7;
    if full_count > 0 {
        let byte_start = (idx / 8) * bw;
        let byte_len = (full_count / 8) * bw;
        T::unpack_groups(
            &packed[byte_start..byte_start + byte_len],
            &mut dst[written..written + full_count],
            bit_width,
        );
        idx += full_count;
        written += full_count;
    }

    // Trailing partial 8-value group (1..=7 values).
    if written < count {
        unpack_partial_group::<T, W>(packed, bit_width, idx / 8, 0, &mut dst[written..count]);
    }
}

/// Decodes one partial 8-value group (`1..=7` elements starting at `lane_start`) directly
/// into `dst`. Kept cold and out of line so aligned tile decoding has no extra
/// `unpack_groups` / `zero_padded_group` call sites or vector register spills.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "cold partial-group ALP decode helper carrying precomputed vector scales"
)]
fn decode_partial_group<T: AlpFloat<W>, const W: usize>(
    packed: &[u8],
    bit_width: u8,
    group_index: usize,
    lane_start: usize,
    dst: &mut [[u8; W]],
    for_bits: T::Int,
    scale0: T,
    scale1: T,
) {
    let byte_start = group_index * usize::from(bit_width);
    let group = T::unpack_group_padded(packed.get(byte_start..).unwrap_or_default(), bit_width);
    for (lane, slot) in dst.iter_mut().enumerate() {
        *slot = T::decode_scalar(group[lane_start + lane], for_bits, scale0, scale1);
    }
}

/// Decodes `dst.len()` values of type `T` starting at vector-local index `in_vector` from
/// `packed` into `dst`.
fn decode_range<T: AlpFloat<W>, const W: usize>(
    packed: &[u8],
    vector: &ActiveVector,
    in_vector: u16,
    dst: &mut [[u8; W]],
) {
    let bit_width = vector.bit_width;
    let for_bits = T::for_bits_from_u64(vector.frame_of_reference);
    let scale0 = T::scale0(vector.factor);
    let scale1 = T::scale1(vector.exponent);
    if bit_width == 0 {
        let constant = T::decode_scalar(T::Int::default(), for_bits, scale0, scale1);
        dst.fill(constant);
        return;
    }

    let bw = usize::from(bit_width);
    let mut idx = usize::from(in_vector);
    let mut written = 0_usize;
    let count = dst.len();

    // Leading partial 8-value group when starting inside a group.
    let lane_start = idx & 7;
    if lane_start != 0 {
        let take = (GROUP_VALUE_COUNT - lane_start).min(count);
        decode_partial_group::<T, W>(
            packed,
            bit_width,
            idx / 8,
            lane_start,
            &mut dst[..take],
            for_bits,
            scale0,
            scale1,
        );
        idx += take;
        written += take;
    }

    // Aligned full 8-value groups: fused register-level unpack + FOR + int-to-float + scale.
    let full_count = (count - written) & !7;
    if full_count > 0 {
        let byte_start = (idx / 8) * bw;
        let out_slice = &mut dst[written..written + full_count];
        T::unpack_alp_groups(
            &packed[byte_start..],
            out_slice.as_flattened_mut(),
            bit_width,
            for_bits,
            scale0,
            scale1,
        );
        idx += full_count;
        written += full_count;
    }

    // Trailing partial 8-value group (1..=7 values).
    if written < count {
        decode_partial_group::<T, W>(
            packed,
            bit_width,
            idx / 8,
            0,
            &mut dst[written..count],
            for_bits,
            scale0,
            scale1,
        );
    }
}

/// Validates that every exception position is `< vector_len` using a branchless reduction
/// and reports whether the positions are non-decreasing (enabling early-exit patching on
/// partial-vector reads).
#[inline]
fn validate_exception_positions(pos_chunks: &[[u8; 2]], vector_len: u16) -> Result<bool, AlpError> {
    if pos_chunks.is_empty() {
        return Ok(true);
    }
    let unsorted = pos_chunks[..pos_chunks.len() - 1]
        .iter()
        .zip(&pos_chunks[1..])
        .fold(false, |acc, (&a, &b)| {
            acc | (u16::from_le_bytes(a) > u16::from_le_bytes(b))
        });
    let max_pos = if unsorted {
        pos_chunks
            .iter()
            .fold(0_u16, |acc, &chunk| acc.max(u16::from_le_bytes(chunk)))
    } else {
        u16::from_le_bytes(pos_chunks[pos_chunks.len() - 1])
    };
    if max_pos >= vector_len {
        return Err(first_oob_exception(pos_chunks, vector_len));
    }
    Ok(!unsorted)
}

/// Cold diagnostic path: returns the first exception position `>= vector_len`.
#[cold]
fn first_oob_exception(pos_chunks: &[[u8; 2]], vector_len: u16) -> AlpError {
    for &chunk in pos_chunks {
        let position = u16::from_le_bytes(chunk);
        if position >= vector_len {
            return AlpError::ExceptionOutOfBounds {
                position,
                vector_len,
            };
        }
    }
    unreachable!("caller verified max_pos >= vector_len")
}

/// Overwrites decoded slots in `dst` (covering vector-local indices `lo..lo + dst.len()`),
/// with the exact raw IEEE-754 bytes of any exceptions landing in that range.
///
/// Kept out of line so `decode_typed` carries no exception-patching or sort state.
#[inline(never)]
fn patch_exceptions<const W: usize>(
    exc_positions: &[u8],
    exc_values: &[u8],
    lo: u16,
    vector: &mut ActiveVector,
    unsorted_scratch: &mut Vec<u32>,
    dst: &mut [[u8; W]],
) {
    visit_exceptions::<W>(
        exc_positions,
        exc_values,
        lo,
        dst.len(),
        vector,
        unsorted_scratch,
        |rel_pos, val_bytes| {
            if let Some(slot) = dst.get_mut(rel_pos) {
                *slot = val_bytes;
            }
        },
    );
}

/// Evaluates `op` over exceptions landing in `in_vector..in_vector + count` and patches
/// their bits in `match_mask`. Kept out of line so `eval_active_subblock` stays compact.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal ALP exception patcher forwarding stream, operator, order mode, and scratch"
)]
fn eval_patch_exceptions<T: AlpFloat<W>, const W: usize>(
    stream: &[u8],
    in_vector: u16,
    count: usize,
    op: ScalarCompareOp<T>,
    total_order: bool,
    active: &mut ActiveVector,
    unsorted_scratch: &mut Vec<u32>,
    match_mask: &mut [u8; 32],
) -> Result<(), AlpError> {
    let pos_start = active.exceptions_pos_start as usize;
    let val_start = active.exceptions_val_start as usize;
    let val_end = val_start + usize::from(active.num_exceptions) * W;
    if val_end > stream.len() || pos_start > val_start {
        return Err(AlpError::UnexpectedEof);
    }
    visit_exceptions::<W>(
        &stream[pos_start..val_start],
        &stream[val_start..val_end],
        in_vector,
        count,
        active,
        unsorted_scratch,
        |rel, raw_bytes| {
            let matched = eval_alp_op(op, T::from_le_bytes(raw_bytes), total_order);
            let bit = 1_u8 << (rel & 7);
            if matched {
                match_mask[rel >> 3] |= bit;
            } else {
                match_mask[rel >> 3] &= !bit;
            }
        },
    );
    Ok(())
}

/// Visits every exception landing in vector-local indices `lo..lo + count` in
/// last-write-wins order, invoking `on_exception(relative_offset, raw_le_bytes)`.
///
/// Full-vector visits scan zipped slices directly with no range test; partial sorted
/// visits resume from `vector.exception_cursor` (binary-searching only after an
/// intra-vector skip) and stop once positions reach `lo + count`.
fn visit_exceptions<const W: usize>(
    exc_positions: &[u8],
    exc_values: &[u8],
    lo: u16,
    count: usize,
    vector: &mut ActiveVector,
    unsorted_scratch: &mut Vec<u32>,
    mut on_exception: impl FnMut(usize, [u8; W]),
) {
    let lo = usize::from(lo);
    let (pos_chunks, _) = exc_positions.as_chunks::<2>();
    let (val_chunks, _) = exc_values.as_chunks::<W>();
    debug_assert_eq!(pos_chunks.len(), val_chunks.len());

    if lo == 0 && count == usize::from(vector.vector_left.get()) {
        for (&pos_bytes, &val_bytes) in pos_chunks.iter().zip(val_chunks.iter()) {
            let pos = usize::from(u16::from_le_bytes(pos_bytes));
            if pos < count {
                on_exception(pos, val_bytes);
            }
        }
        return;
    }

    let hi = lo + count;
    match vector.exceptions {
        ExceptionState::SortedAt(_) | ExceptionState::SortedNeedsSearch => {
            let start = match vector.exceptions {
                ExceptionState::SortedAt(idx) => usize::from(idx),
                _ => {
                    pos_chunks.partition_point(|&bytes| usize::from(u16::from_le_bytes(bytes)) < lo)
                }
            };
            let mut advanced = 0_usize;
            for (&pos_bytes, &val_bytes) in pos_chunks[start..].iter().zip(&val_chunks[start..]) {
                let pos = usize::from(u16::from_le_bytes(pos_bytes));
                if pos >= hi {
                    break;
                }
                on_exception(pos.wrapping_sub(lo), val_bytes);
                advanced += 1;
            }
            vector.exceptions =
                ExceptionState::SortedAt(u16::try_from(start + advanced).unwrap_or(u16::MAX));
        }
        ExceptionState::UnsortedPending
        | ExceptionState::UnsortedCachedAt(_)
        | ExceptionState::UnsortedCachedNeedsSearch => {
            visit_unsorted_exceptions::<W>(
                pos_chunks,
                val_chunks,
                lo,
                hi,
                vector,
                unsorted_scratch,
                on_exception,
            );
        }
    }
}

/// Cold path for partial-vector reads over unsorted exception positions: sorts
/// `(position << 16) | wire_index` once per vector into `unsorted_scratch` so repeated
/// partial reads stay O(E log E + V), preserving last-write-wins order on duplicates.
#[cold]
#[inline(never)]
fn visit_unsorted_exceptions<const W: usize>(
    pos_chunks: &[[u8; 2]],
    val_chunks: &[[u8; W]],
    lo: usize,
    hi: usize,
    vector: &mut ActiveVector,
    unsorted_scratch: &mut Vec<u32>,
    mut on_exception: impl FnMut(usize, [u8; W]),
) {
    let needs_sort = match vector.exceptions {
        ExceptionState::UnsortedCachedAt(_) | ExceptionState::UnsortedCachedNeedsSearch => {
            unsorted_scratch.len() != pos_chunks.len()
        }
        ExceptionState::UnsortedPending
        | ExceptionState::SortedAt(_)
        | ExceptionState::SortedNeedsSearch => true,
    };
    if needs_sort {
        unsorted_scratch.clear();
        unsorted_scratch.reserve(pos_chunks.len());
        for (idx, &pos_bytes) in pos_chunks.iter().enumerate() {
            let pos = u32::from(u16::from_le_bytes(pos_bytes));
            unsorted_scratch.push((pos << 16) | (idx as u32));
        }
        unsorted_scratch.sort_unstable();
        vector.exceptions = if lo == 0 {
            ExceptionState::UnsortedCachedAt(0)
        } else {
            ExceptionState::UnsortedCachedNeedsSearch
        };
    }

    let start = if let ExceptionState::UnsortedCachedAt(idx) = vector.exceptions {
        usize::from(idx)
    } else {
        let lo_key = (lo as u32) << 16;
        unsorted_scratch.partition_point(|&entry| entry < lo_key)
    };
    let mut advanced = 0_usize;
    for &entry in &unsorted_scratch[start..] {
        let pos = (entry >> 16) as usize;
        if pos >= hi {
            break;
        }
        let exc_idx = (entry & 0xFFFF) as usize;
        on_exception(pos.wrapping_sub(lo), val_chunks[exc_idx]);
        advanced += 1;
    }
    vector.exceptions =
        ExceptionState::UnsortedCachedAt(u16::try_from(start + advanced).unwrap_or(u16::MAX));
}

// ============================================================================
// Parquet 2.14.0 ALP Encoder (mode 0 = ALP, integer_encoding 0 = FOR + bitpack)
// ============================================================================

/// Default ALP encoding vector size (`1 << 10 = 1,024` elements per vector).
const ALP_ENCODE_LOG_VECTOR_SIZE: u8 = 10;
const ALP_ENCODE_VECTOR_SIZE: usize = 1 << ALP_ENCODE_LOG_VECTOR_SIZE;
/// Top-K `(exponent, factor)` pairs cached once per chunk for 2-level ALP sampling.
const ALP_TOP_K: usize = 5;

/// Top-K `(exponent, factor)` candidates discovered once per chunk via coarse sampling.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AlpSampleCache {
    pairs: [(u8, u8); ALP_TOP_K],
    len: usize,
}

impl Default for AlpSampleCache {
    fn default() -> Self {
        Self {
            pairs: [(0, 0); ALP_TOP_K],
            len: 0,
        }
    }
}

impl AlpSampleCache {
    #[inline]
    fn as_slice(&self) -> &[(u8, u8)] {
        &self.pairs[..self.len]
    }
}

/// Exact IEEE-754 `-2^31` (`i32::MIN`) and `+2^31` (`i32::MAX + 1`) as `f32`.
const F32_I32_MIN: f32 = f32::from_bits(0xCF00_0000);
const F32_I32_BOUND: f32 = f32::from_bits(0x4F00_0000);
/// Exact IEEE-754 `-2^63` (`i64::MIN`) and `+2^63` (`i64::MAX + 1`) as `f64`.
const F64_I64_MIN: f64 = f64::from_bits(0xC3E0_0000_0000_0000);
const F64_I64_BOUND: f64 = f64::from_bits(0x43E0_0000_0000_0000);

#[inline]
fn try_encode_f32_scalars(
    v: f32,
    pow_e: f32,
    neg_e: f32,
    pow_f: f32,
    neg_f: f32,
    has_f: bool,
) -> Option<i32> {
    let scaled = if has_f {
        (v * pow_e) * neg_f
    } else {
        v * pow_e
    };
    let rounded = scaled.round_ties_even();
    if !rounded.is_finite() || rounded < F32_I32_MIN || rounded >= F32_I32_BOUND {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "bounds check above guarantees finite value in [i32::MIN, 2^31)"
    )]
    let cand = rounded as i32;
    #[expect(
        clippy::cast_precision_loss,
        reason = "exact round-trip verified below against v.to_bits()"
    )]
    let decoded = if has_f {
        ((cand as f32) * pow_f) * neg_e
    } else {
        (cand as f32) * neg_e
    };
    (decoded.to_bits() == v.to_bits()).then_some(cand)
}

#[inline]
fn try_encode_f64_scalars(
    v: f64,
    pow_e: f64,
    neg_e: f64,
    pow_f: f64,
    neg_f: f64,
    has_f: bool,
) -> Option<i64> {
    let scaled = if has_f {
        (v * pow_e) * neg_f
    } else {
        v * pow_e
    };
    let rounded = scaled.round_ties_even();
    if !rounded.is_finite() || rounded < F64_I64_MIN || rounded >= F64_I64_BOUND {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "bounds check above guarantees finite value in [i64::MIN, 2^63)"
    )]
    let cand = rounded as i64;
    #[expect(
        clippy::cast_precision_loss,
        reason = "exact round-trip verified below against v.to_bits()"
    )]
    let decoded = if has_f {
        ((cand as f64) * pow_f) * neg_e
    } else {
        (cand as f64) * neg_e
    };
    (decoded.to_bits() == v.to_bits()).then_some(cand)
}

/// Scores `(e, f)` on `sample`, returning `None` early via exact branch-and-bound once
/// exception cost alone reaches `cutoff`.
fn score_pair_f32_bounded(sample: &[f32], e: u8, f: u8, cutoff: usize) -> Option<(usize, usize)> {
    const EXC_BITS: usize = 16 + 32;
    let pow_e = POW10_F32[usize::from(e)];
    let neg_e = NEG_POW10_F32[usize::from(e)];
    let pow_f = POW10_F32[usize::from(f)];
    let neg_f = NEG_POW10_F32[usize::from(f)];
    let has_f = f != 0;

    let mut exc = 0_usize;
    let mut lo = i32::MAX;
    let mut hi = i32::MIN;
    let mut any = false;
    for &v in sample {
        if let Some(c) = try_encode_f32_scalars(v, pow_e, neg_e, pow_f, neg_f, has_f) {
            lo = lo.min(c);
            hi = hi.max(c);
            any = true;
        } else {
            exc += 1;
            if exc * EXC_BITS >= cutoff {
                return None;
            }
        }
    }
    let bw = if any {
        let range = hi.wrapping_sub(lo).cast_unsigned();
        range.bit_width() as usize
    } else {
        0
    };
    let est_bits = sample.len() * bw + exc * EXC_BITS;
    Some((est_bits, exc))
}

/// Scores `(e, f)` on `sample`, returning `None` early via exact branch-and-bound once
/// exception cost alone reaches `cutoff`.
fn score_pair_f64_bounded(sample: &[f64], e: u8, f: u8, cutoff: usize) -> Option<(usize, usize)> {
    const EXC_BITS: usize = 16 + 64;
    let pow_e = POW10_F64[usize::from(e)];
    let neg_e = NEG_POW10_F64[usize::from(e)];
    let pow_f = POW10_F64[usize::from(f)];
    let neg_f = NEG_POW10_F64[usize::from(f)];
    let has_f = f != 0;

    let mut exc = 0_usize;
    let mut lo = i64::MAX;
    let mut hi = i64::MIN;
    let mut any = false;
    for &v in sample {
        if let Some(c) = try_encode_f64_scalars(v, pow_e, neg_e, pow_f, neg_f, has_f) {
            lo = lo.min(c);
            hi = hi.max(c);
            any = true;
        } else {
            exc += 1;
            if exc * EXC_BITS >= cutoff {
                return None;
            }
        }
    }
    let bw = if any {
        let range = hi.wrapping_sub(lo).cast_unsigned();
        range.bit_width() as usize
    } else {
        0
    };
    let est_bits = sample.len() * bw + exc * EXC_BITS;
    Some((est_bits, exc))
}

fn insert_top_k(
    top: &mut [(usize, u8, u8); ALP_TOP_K],
    len: &mut usize,
    cost: usize,
    e: u8,
    f: u8,
) {
    let mut pos = *len;
    while pos > 0 && cost < top[pos - 1].0 {
        if pos < ALP_TOP_K {
            top[pos] = top[pos - 1];
        }
        pos -= 1;
    }
    if pos < ALP_TOP_K {
        top[pos] = (cost, e, f);
        if *len < ALP_TOP_K {
            *len += 1;
        }
    }
}

/// Level-1 ALP chunk sampler for `FLOAT`: searches all 66 `(e, f)` pairs on up to 256
/// strided values (with exact branch-and-bound pruning) and returns
/// `(top_k_cache, best_exception_rate)`.
#[expect(
    clippy::cast_precision_loss,
    reason = "exception ratio is a heuristic over <= 256 samples"
)]
pub(crate) fn alp_sample_chunk_f32(values_le: &[u8]) -> (AlpSampleCache, f64) {
    let (chunks, _) = values_le.as_chunks::<4>();
    if chunks.is_empty() {
        return (AlpSampleCache::default(), 0.0);
    }
    let step = (chunks.len() / 256).max(1);
    let mut sample = [0.0_f32; 256];
    let mut n = 0_usize;
    let mut idx = 0_usize;
    while idx < chunks.len() && n < 256 {
        sample[n] = f32::from_le_bytes(chunks[idx]);
        n += 1;
        idx += step;
    }
    let mut top = [(usize::MAX, 0_u8, 0_u8); ALP_TOP_K];
    let mut top_len = 0_usize;
    let mut best_exc = n;
    let mut best_cost = usize::MAX;
    for e in 0..=ALP_EXPONENT_MAX_F32 {
        for f in 0..=e {
            let cutoff = if top_len == ALP_TOP_K {
                top[ALP_TOP_K - 1].0
            } else {
                usize::MAX
            };
            let Some((cost, exc)) = score_pair_f32_bounded(&sample[..n], e, f, cutoff) else {
                continue;
            };
            if cost < best_cost {
                best_cost = cost;
                best_exc = exc;
            }
            insert_top_k(&mut top, &mut top_len, cost, e, f);
        }
    }
    let mut cache = AlpSampleCache {
        pairs: [(0, 0); ALP_TOP_K],
        len: top_len,
    };
    for i in 0..top_len {
        cache.pairs[i] = (top[i].1, top[i].2);
    }
    (cache, (best_exc as f64) / (n as f64))
}

/// Level-1 ALP chunk sampler for `DOUBLE`: searches all 190 `(e, f)` pairs on up to 256
/// strided values (with exact branch-and-bound pruning) and returns
/// `(top_k_cache, best_exception_rate)`.
#[expect(
    clippy::cast_precision_loss,
    reason = "exception ratio is a heuristic over <= 256 samples"
)]
pub(crate) fn alp_sample_chunk_f64(values_le: &[u8]) -> (AlpSampleCache, f64) {
    let (chunks, _) = values_le.as_chunks::<8>();
    if chunks.is_empty() {
        return (AlpSampleCache::default(), 0.0);
    }
    let step = (chunks.len() / 256).max(1);
    let mut sample = [0.0_f64; 256];
    let mut n = 0_usize;
    let mut idx = 0_usize;
    while idx < chunks.len() && n < 256 {
        sample[n] = f64::from_le_bytes(chunks[idx]);
        n += 1;
        idx += step;
    }
    let mut top = [(usize::MAX, 0_u8, 0_u8); ALP_TOP_K];
    let mut top_len = 0_usize;
    let mut best_exc = n;
    let mut best_cost = usize::MAX;
    for e in 0..=ALP_EXPONENT_MAX_F64 {
        for f in 0..=e {
            let cutoff = if top_len == ALP_TOP_K {
                top[ALP_TOP_K - 1].0
            } else {
                usize::MAX
            };
            let Some((cost, exc)) = score_pair_f64_bounded(&sample[..n], e, f, cutoff) else {
                continue;
            };
            if cost < best_cost {
                best_cost = cost;
                best_exc = exc;
            }
            insert_top_k(&mut top, &mut top_len, cost, e, f);
        }
    }
    let mut cache = AlpSampleCache {
        pairs: [(0, 0); ALP_TOP_K],
        len: top_len,
    };
    for i in 0..top_len {
        cache.pairs[i] = (top[i].1, top[i].2);
    }
    (cache, (best_exc as f64) / (n as f64))
}

/// Reusable per-page scratch buffers for `FLOAT` ALP vector encoding (allocated once per
/// page instead of re-zeroed per 1,024-value vector).
struct AlpVectorScratchF32 {
    encoded: [i32; ALP_ENCODE_VECTOR_SIZE],
    exc_pos: [u16; ALP_ENCODE_VECTOR_SIZE],
    exc_val: [u32; ALP_ENCODE_VECTOR_SIZE],
    deltas: [u32; ALP_ENCODE_VECTOR_SIZE],
}

impl AlpVectorScratchF32 {
    const fn new() -> Self {
        Self {
            encoded: [0; ALP_ENCODE_VECTOR_SIZE],
            exc_pos: [0; ALP_ENCODE_VECTOR_SIZE],
            exc_val: [0; ALP_ENCODE_VECTOR_SIZE],
            deltas: [0; ALP_ENCODE_VECTOR_SIZE],
        }
    }
}

/// Reusable per-page scratch buffers for `DOUBLE` ALP vector encoding (allocated once per
/// page instead of re-zeroed per 1,024-value vector).
struct AlpVectorScratchF64 {
    encoded: [i64; ALP_ENCODE_VECTOR_SIZE],
    exc_pos: [u16; ALP_ENCODE_VECTOR_SIZE],
    exc_val: [u64; ALP_ENCODE_VECTOR_SIZE],
    deltas: [u64; ALP_ENCODE_VECTOR_SIZE],
}

impl AlpVectorScratchF64 {
    const fn new() -> Self {
        Self {
            encoded: [0; ALP_ENCODE_VECTOR_SIZE],
            exc_pos: [0; ALP_ENCODE_VECTOR_SIZE],
            exc_val: [0; ALP_ENCODE_VECTOR_SIZE],
            deltas: [0; ALP_ENCODE_VECTOR_SIZE],
        }
    }
}

/// Encodes packed little-endian `FLOAT` values into Parquet 2.14 `ALP` appended to `out`.
///
/// When `allow_fallback` is `true`, aborts and restores `out` (returning `false`) if the
/// first 2 vectors exceed 15% exceptions or the finished page exceeds `0.95 * values_le.len()`.
pub(crate) fn encode_alp_f32_bytes(
    values_le: &[u8],
    cache: &mut AlpSampleCache,
    allow_fallback: bool,
    out: &mut Vec<u8>,
) -> bool {
    debug_assert!(values_le.len().is_multiple_of(4));
    let (chunks, _) = values_le.as_chunks::<4>();
    if chunks.is_empty() {
        return true;
    }
    if cache.len == 0 {
        let (sampled, _) = alp_sample_chunk_f32(values_le);
        *cache = sampled;
    }
    let start = out.len();
    let vector_count = chunks.len().div_ceil(ALP_ENCODE_VECTOR_SIZE);
    out.push(ALP_COMPRESSION_MODE);
    out.push(ALP_INTEGER_ENCODING);
    out.push(ALP_ENCODE_LOG_VECTOR_SIZE);
    out.extend_from_slice(&(chunks.len() as u32).cast_signed().to_le_bytes());

    let offset_table_start = out.len();
    out.resize(offset_table_start + vector_count * 4, 0);

    let mut scratch = AlpVectorScratchF32::new();
    let mut early_exc = 0_usize;
    let mut early_vals = 0_usize;
    for (vec_idx, vec_chunks) in chunks.chunks(ALP_ENCODE_VECTOR_SIZE).enumerate() {
        let rel_offset = (out.len() - offset_table_start) as u32;
        let slot = offset_table_start + vec_idx * 4;
        out[slot..slot + 4].copy_from_slice(&rel_offset.to_le_bytes());

        let exc_count = encode_alp_vector_f32(vec_chunks, cache.as_slice(), &mut scratch, out);
        if allow_fallback && vec_idx < 2 {
            early_exc += exc_count;
            early_vals += vec_chunks.len();
            if vec_idx == 1 && early_exc * 100 > early_vals * 15 {
                out.truncate(start);
                return false;
            }
        }
    }
    if allow_fallback && (out.len() - start) * 20 > values_le.len() * 19 {
        out.truncate(start);
        return false;
    }
    true
}

fn encode_alp_vector_f32(
    vec_chunks: &[[u8; 4]],
    candidates: &[(u8, u8)],
    scratch: &mut AlpVectorScratchF32,
    out: &mut Vec<u8>,
) -> usize {
    let vec_len = vec_chunks.len();
    let (e, f) = if candidates.len() == 1 {
        candidates[0]
    } else {
        let step = (vec_len / 32).max(1);
        let mut mini = [0.0_f32; 32];
        let mut m = 0_usize;
        let mut idx = 0_usize;
        while idx < vec_len && m < 32 {
            mini[m] = f32::from_le_bytes(vec_chunks[idx]);
            m += 1;
            idx += step;
        }
        let mut best = (0_u8, 0_u8);
        let mut best_cost = usize::MAX;
        for &(ce, cf) in candidates {
            if let Some((cost, _)) = score_pair_f32_bounded(&mini[..m], ce, cf, best_cost)
                && cost < best_cost
            {
                best_cost = cost;
                best = (ce, cf);
            }
        }
        best
    };

    let pow_e = POW10_F32[usize::from(e)];
    let neg_e = NEG_POW10_F32[usize::from(e)];
    let pow_f = POW10_F32[usize::from(f)];
    let neg_f = NEG_POW10_F32[usize::from(f)];
    let has_f = f != 0;

    let mut exc_count = 0_usize;
    let mut min_int = i32::MAX;
    let mut max_int = i32::MIN;
    let mut has_non_exc = false;

    for (i, &raw) in vec_chunks.iter().enumerate() {
        let v = f32::from_le_bytes(raw);
        if let Some(c) = try_encode_f32_scalars(v, pow_e, neg_e, pow_f, neg_f, has_f) {
            scratch.encoded[i] = c;
            min_int = min_int.min(c);
            max_int = max_int.max(c);
            has_non_exc = true;
        } else {
            scratch.exc_pos[exc_count] = i as u16;
            scratch.exc_val[exc_count] = v.to_bits();
            exc_count += 1;
        }
    }

    let for_val = if has_non_exc { min_int } else { 0 };
    let max_delta = if has_non_exc {
        max_int.wrapping_sub(for_val).cast_unsigned()
    } else {
        0
    };
    let bw = max_delta.bit_width() as u8;
    for &p in &scratch.exc_pos[..exc_count] {
        scratch.encoded[usize::from(p)] = for_val;
    }

    for (dst, &val) in scratch.deltas[..vec_len]
        .iter_mut()
        .zip(&scratch.encoded[..vec_len])
    {
        *dst = val.wrapping_sub(for_val).cast_unsigned();
    }

    out.push(e);
    out.push(f);
    out.extend_from_slice(&(exc_count as u16).to_le_bytes());
    out.extend_from_slice(&for_val.to_le_bytes());
    out.push(bw);

    if bw > 0 {
        let full_len = vec_len & !7;
        let full_bytes = (full_len / 8) * usize::from(bw);
        let p_start = out.len();
        out.resize(p_start + full_bytes, 0);
        pack_groups_u32(&scratch.deltas[..full_len], &mut out[p_start..], bw);
        let rem = vec_len & 7;
        if rem > 0 {
            let mut tail_vals = [0_u32; 8];
            tail_vals[..rem].copy_from_slice(&scratch.deltas[full_len..vec_len]);
            let mut tail_bytes = [0_u8; 32];
            pack_groups_u32(&tail_vals, &mut tail_bytes[..usize::from(bw)], bw);
            let exact_rem_bytes = (rem * usize::from(bw)).div_ceil(8);
            out.extend_from_slice(&tail_bytes[..exact_rem_bytes]);
        }
    }
    for &p in &scratch.exc_pos[..exc_count] {
        out.extend_from_slice(&p.to_le_bytes());
    }
    for &bits in &scratch.exc_val[..exc_count] {
        out.extend_from_slice(&bits.to_le_bytes());
    }
    exc_count
}

/// Encodes packed little-endian `DOUBLE` values into Parquet 2.14 `ALP` appended to `out`.
///
/// When `allow_fallback` is `true`, aborts and restores `out` (returning `false`) if the
/// first 2 vectors exceed 15% exceptions or the finished page exceeds `0.95 * values_le.len()`.
pub(crate) fn encode_alp_f64_bytes(
    values_le: &[u8],
    cache: &mut AlpSampleCache,
    allow_fallback: bool,
    out: &mut Vec<u8>,
) -> bool {
    debug_assert!(values_le.len().is_multiple_of(8));
    let (chunks, _) = values_le.as_chunks::<8>();
    if chunks.is_empty() {
        return true;
    }
    if cache.len == 0 {
        let (sampled, _) = alp_sample_chunk_f64(values_le);
        *cache = sampled;
    }
    let start = out.len();
    let vector_count = chunks.len().div_ceil(ALP_ENCODE_VECTOR_SIZE);
    out.push(ALP_COMPRESSION_MODE);
    out.push(ALP_INTEGER_ENCODING);
    out.push(ALP_ENCODE_LOG_VECTOR_SIZE);
    out.extend_from_slice(&(chunks.len() as u32).cast_signed().to_le_bytes());

    let offset_table_start = out.len();
    out.resize(offset_table_start + vector_count * 4, 0);

    let mut scratch = AlpVectorScratchF64::new();
    let mut early_exc = 0_usize;
    let mut early_vals = 0_usize;
    for (vec_idx, vec_chunks) in chunks.chunks(ALP_ENCODE_VECTOR_SIZE).enumerate() {
        let rel_offset = (out.len() - offset_table_start) as u32;
        let slot = offset_table_start + vec_idx * 4;
        out[slot..slot + 4].copy_from_slice(&rel_offset.to_le_bytes());

        let exc_count = encode_alp_vector_f64(vec_chunks, cache.as_slice(), &mut scratch, out);
        if allow_fallback && vec_idx < 2 {
            early_exc += exc_count;
            early_vals += vec_chunks.len();
            if vec_idx == 1 && early_exc * 100 > early_vals * 15 {
                out.truncate(start);
                return false;
            }
        }
    }
    if allow_fallback && (out.len() - start) * 20 > values_le.len() * 19 {
        out.truncate(start);
        return false;
    }
    true
}

fn encode_alp_vector_f64(
    vec_chunks: &[[u8; 8]],
    candidates: &[(u8, u8)],
    scratch: &mut AlpVectorScratchF64,
    out: &mut Vec<u8>,
) -> usize {
    let vec_len = vec_chunks.len();
    let (e, f) = if candidates.len() == 1 {
        candidates[0]
    } else {
        let step = (vec_len / 32).max(1);
        let mut mini = [0.0_f64; 32];
        let mut m = 0_usize;
        let mut idx = 0_usize;
        while idx < vec_len && m < 32 {
            mini[m] = f64::from_le_bytes(vec_chunks[idx]);
            m += 1;
            idx += step;
        }
        let mut best = (0_u8, 0_u8);
        let mut best_cost = usize::MAX;
        for &(ce, cf) in candidates {
            if let Some((cost, _)) = score_pair_f64_bounded(&mini[..m], ce, cf, best_cost)
                && cost < best_cost
            {
                best_cost = cost;
                best = (ce, cf);
            }
        }
        best
    };

    let pow_e = POW10_F64[usize::from(e)];
    let neg_e = NEG_POW10_F64[usize::from(e)];
    let pow_f = POW10_F64[usize::from(f)];
    let neg_f = NEG_POW10_F64[usize::from(f)];
    let has_f = f != 0;

    let mut exc_count = 0_usize;
    let mut min_int = i64::MAX;
    let mut max_int = i64::MIN;
    let mut has_non_exc = false;

    for (i, &raw) in vec_chunks.iter().enumerate() {
        let v = f64::from_le_bytes(raw);
        if let Some(c) = try_encode_f64_scalars(v, pow_e, neg_e, pow_f, neg_f, has_f) {
            scratch.encoded[i] = c;
            min_int = min_int.min(c);
            max_int = max_int.max(c);
            has_non_exc = true;
        } else {
            scratch.exc_pos[exc_count] = i as u16;
            scratch.exc_val[exc_count] = v.to_bits();
            exc_count += 1;
        }
    }

    let for_val = if has_non_exc { min_int } else { 0 };
    let max_delta = if has_non_exc {
        max_int.wrapping_sub(for_val).cast_unsigned()
    } else {
        0
    };
    let bw = max_delta.bit_width() as u8;
    for &p in &scratch.exc_pos[..exc_count] {
        scratch.encoded[usize::from(p)] = for_val;
    }

    for (dst, &val) in scratch.deltas[..vec_len]
        .iter_mut()
        .zip(&scratch.encoded[..vec_len])
    {
        *dst = val.wrapping_sub(for_val).cast_unsigned();
    }

    out.push(e);
    out.push(f);
    out.extend_from_slice(&(exc_count as u16).to_le_bytes());
    out.extend_from_slice(&for_val.to_le_bytes());
    out.push(bw);

    if bw > 0 {
        let full_len = vec_len & !7;
        let full_bytes = (full_len / 8) * usize::from(bw);
        let p_start = out.len();
        out.resize(p_start + full_bytes, 0);
        pack_groups_u64(&scratch.deltas[..full_len], &mut out[p_start..], bw);
        let rem = vec_len & 7;
        if rem > 0 {
            let mut tail_vals = [0_u64; 8];
            tail_vals[..rem].copy_from_slice(&scratch.deltas[full_len..vec_len]);
            let mut tail_bytes = [0_u8; 64];
            pack_groups_u64(&tail_vals, &mut tail_bytes[..usize::from(bw)], bw);
            let exact_rem_bytes = (rem * usize::from(bw)).div_ceil(8);
            out.extend_from_slice(&tail_bytes[..exact_rem_bytes]);
        }
    }
    for &p in &scratch.exc_pos[..exc_count] {
        out.extend_from_slice(&p.to_le_bytes());
    }
    for &bits in &scratch.exc_val[..exc_count] {
        out.extend_from_slice(&bits.to_le_bytes());
    }
    exc_count
}

#[cfg(test)]
mod test_support {
    //! Hand-built `ALP` stream builder and independent scalar reference decoder for unit
    //! tests.

    use super::{
        ALP_COMPRESSION_MODE, ALP_INTEGER_ENCODING, AlpValueType, NEG_POW10_F32, NEG_POW10_F64,
        POW10_F32, POW10_F64,
    };
    use crate::primitives::pack_lsb_u64;

    /// One ALP vector specification, holding raw unsigned deltas, FOR bits, decimal scaling
    /// parameters, and raw IEEE-754 exception bits.
    #[derive(Debug, Clone)]
    pub(super) struct AlpVectorSpec {
        pub(super) exponent: u8,
        pub(super) factor: u8,
        /// Raw FOR bits (low 32 bits for `FLOAT`, full 64 bits for `DOUBLE`).
        pub(super) frame_of_reference: u64,
        pub(super) bit_width: u8,
        /// Unsigned bit-packed deltas (each must fit in `bit_width` bits; when `bit_width == 0`,
        /// every delta must be `0`).
        pub(super) deltas: Vec<u64>,
        /// `(vector_local_position, raw_ieee754_bits)` patches (may be in any order, including
        /// unsorted or duplicate positions).
        pub(super) exceptions: Vec<(u16, u64)>,
    }

    impl AlpVectorSpec {
        /// Serializes this vector according to the Parquet 2.14.0 ALP specification.
        pub(super) fn encode(&self, value_type: AlpValueType) -> Vec<u8> {
            let mut out = Vec::new();
            out.push(self.exponent);
            out.push(self.factor);
            let num_exceptions = u16::try_from(self.exceptions.len()).unwrap();
            out.extend_from_slice(&num_exceptions.to_le_bytes());
            match value_type {
                AlpValueType::Float => {
                    // The test spec stores a 32-bit frame of reference in the low bits.
                    let for_u32 = (self.frame_of_reference & 0xFFFF_FFFF) as u32;
                    out.extend_from_slice(&for_u32.to_le_bytes());
                }
                AlpValueType::Double => {
                    out.extend_from_slice(&self.frame_of_reference.to_le_bytes());
                }
            }
            out.push(self.bit_width);
            out.extend_from_slice(&pack_lsb_u64(&self.deltas, self.bit_width));
            for &(pos, _) in &self.exceptions {
                out.extend_from_slice(&pos.to_le_bytes());
            }
            for &(_, bits) in &self.exceptions {
                match value_type {
                    AlpValueType::Float => {
                        // The test spec stores an `f32`'s raw bits in the low bits.
                        let bits_u32 = (bits & 0xFFFF_FFFF) as u32;
                        out.extend_from_slice(&bits_u32.to_le_bytes());
                    }
                    AlpValueType::Double => {
                        out.extend_from_slice(&bits.to_le_bytes());
                    }
                }
            }
            out
        }

        /// Independent reference decode of this vector into exact little-endian IEEE-754 bytes.
        pub(super) fn expected_bytes(&self, value_type: AlpValueType) -> Vec<u8> {
            let value_size = value_type.value_size();
            let mut out = Vec::with_capacity(self.deltas.len() * value_size);
            match value_type {
                AlpValueType::Float => {
                    // The low bits: 32-bit frames of reference and deltas (`encode`).
                    let for_u32 = (self.frame_of_reference & 0xFFFF_FFFF) as u32;
                    let p = POW10_F32[usize::from(self.factor)];
                    let np = NEG_POW10_F32[usize::from(self.exponent)];
                    for &delta in &self.deltas {
                        let encoded = ((delta & 0xFFFF_FFFF) as u32)
                            .wrapping_add(for_u32)
                            .cast_signed();
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "ALP normative decode converts i32 to f32"
                        )]
                        let value = ((encoded as f32) * p) * np;
                        out.extend_from_slice(&value.to_le_bytes());
                    }
                    for &(pos, bits) in &self.exceptions {
                        let start = usize::from(pos) * 4;
                        // An `f32`'s raw bits, in the low bits.
                        let raw = ((bits & 0xFFFF_FFFF) as u32).to_le_bytes();
                        out[start..start + 4].copy_from_slice(&raw);
                    }
                }
                AlpValueType::Double => {
                    let for_u64 = self.frame_of_reference;
                    let p = POW10_F64[usize::from(self.factor)];
                    let np = NEG_POW10_F64[usize::from(self.exponent)];
                    for &delta in &self.deltas {
                        let encoded = delta.wrapping_add(for_u64).cast_signed();
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "ALP normative decode converts i64 to f64"
                        )]
                        let value = ((encoded as f64) * p) * np;
                        out.extend_from_slice(&value.to_le_bytes());
                    }
                    for &(pos, bits) in &self.exceptions {
                        let start = usize::from(pos) * 8;
                        out[start..start + 8].copy_from_slice(&bits.to_le_bytes());
                    }
                }
            }
            out
        }
    }

    /// One ALP values section made of zero or more vectors.
    #[derive(Debug, Clone)]
    pub(super) struct AlpPageSpec {
        pub(super) value_type: AlpValueType,
        pub(super) log_vector_size: u8,
        pub(super) vectors: Vec<AlpVectorSpec>,
    }

    impl AlpPageSpec {
        /// Total number of elements across all vectors.
        pub(super) fn num_elements(&self) -> u32 {
            let total: usize = self.vectors.iter().map(|v| v.deltas.len()).sum();
            u32::try_from(total).unwrap()
        }

        /// Serializes the full ALP values section (7-byte header + offset table + vectors).
        pub(super) fn encode(&self) -> Vec<u8> {
            let num_elements = self.num_elements();
            let encoded_vectors: Vec<Vec<u8>> = self
                .vectors
                .iter()
                .map(|v| v.encode(self.value_type))
                .collect();
            let offsets_size = u32::try_from(encoded_vectors.len() * 4).unwrap();

            let mut out = Vec::new();
            out.push(ALP_COMPRESSION_MODE);
            out.push(ALP_INTEGER_ENCODING);
            out.push(self.log_vector_size);
            out.extend_from_slice(&i32::try_from(num_elements).unwrap().to_le_bytes());

            let mut cursor = offsets_size;
            for vec_bytes in &encoded_vectors {
                out.extend_from_slice(&cursor.to_le_bytes());
                cursor += u32::try_from(vec_bytes.len()).unwrap();
            }
            for vec_bytes in &encoded_vectors {
                out.extend_from_slice(vec_bytes);
            }
            out
        }

        /// Reference-decoded little-endian bytes for all vectors in this section.
        pub(super) fn expected_bytes(&self) -> Vec<u8> {
            let mut out = Vec::new();
            for vec_spec in &self.vectors {
                out.extend_from_slice(&vec_spec.expected_bytes(self.value_type));
            }
            out
        }
    }

    /// Builds a 7-byte ALP header with `num_elements == 0`.
    pub(super) fn empty_header(log_vector_size: u8) -> Vec<u8> {
        vec![
            ALP_COMPRESSION_MODE,
            ALP_INTEGER_ENCODING,
            log_vector_size,
            0,
            0,
            0,
            0,
        ]
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::test_support::{AlpPageSpec, AlpVectorSpec, empty_header};
    use super::{ALP_HEADER_SIZE, AlpDecoder, AlpValueType};
    use crate::errors::AlpError;

    fn decode_in_batches(
        stream: &[u8],
        value_type: AlpValueType,
        skip: u32,
        batch_values: usize,
    ) -> Result<(Vec<u8>, AlpDecoder), AlpError> {
        let mut decoder = AlpDecoder::new(stream, value_type)?;
        decoder.skip(stream, skip)?;
        let value_size = value_type.value_size();
        let remaining = (decoder.value_count() - skip) as usize;
        let mut out = Vec::with_capacity(remaining * value_size);
        let mut scratch = Vec::new();
        let mut done = 0;
        while done < remaining {
            let take = batch_values.min(remaining - done);
            let mut buf = vec![0xA5_u8; take * value_size];
            decoder.decode(stream, &mut buf, &mut scratch)?;
            out.extend_from_slice(&buf);
            done += take;
        }
        decoder.check_values_read()?;
        Ok((out, decoder))
    }

    #[test]
    fn empty_and_zero_element_sections() {
        for value_type in [AlpValueType::Float, AlpValueType::Double] {
            // 0-byte empty section.
            let mut dec = AlpDecoder::new(&[], value_type).unwrap();
            assert_eq!(dec.value_count(), 0);
            assert_eq!(dec.size_read(), 0);
            assert_eq!(dec.check_values_read(), Ok(()));
            let mut scratch = Vec::new();
            assert_eq!(dec.decode(&[], &mut [], &mut scratch), Ok(()));
            assert_eq!(dec.skip(&[], 0), Ok(()));
            assert_eq!(
                dec.decode(&[], &mut vec![0_u8; value_type.value_size()], &mut scratch),
                Err(AlpError::ValueCount {
                    value_count: 0,
                    read: 1,
                })
            );
            assert_eq!(
                dec.skip(&[], 1),
                Err(AlpError::ValueCount {
                    value_count: 0,
                    read: 1,
                })
            );

            // 7-byte header with num_elements == 0.
            let header = empty_header(10);
            let mut hdr_dec = AlpDecoder::new(&header, value_type).unwrap();
            assert_eq!(hdr_dec.value_count(), 0);
            assert_eq!(hdr_dec.size_read(), ALP_HEADER_SIZE as u64);
            assert_eq!(hdr_dec.check_values_read(), Ok(()));
            assert_eq!(hdr_dec.decode(&header, &mut [], &mut scratch), Ok(()));
            assert_eq!(hdr_dec.skip(&header, 0), Ok(()));
        }
    }

    #[test]
    fn header_error_paths() {
        for value_type in [AlpValueType::Float, AlpValueType::Double] {
            // Truncated header (1..7 bytes).
            for len in 1..ALP_HEADER_SIZE {
                assert_eq!(
                    AlpDecoder::new(&vec![0_u8; len], value_type),
                    Err(AlpError::UnexpectedEof),
                    "len {len}"
                );
            }
            // Unsupported compression_mode != 0.
            let mut bad_mode = empty_header(10);
            bad_mode[0] = 1;
            assert_eq!(
                AlpDecoder::new(&bad_mode, value_type),
                Err(AlpError::UnsupportedCompressionMode { mode: 1 })
            );
            // Unsupported integer_encoding != 0.
            let mut bad_int = empty_header(10);
            bad_int[1] = 2;
            assert_eq!(
                AlpDecoder::new(&bad_int, value_type),
                Err(AlpError::UnsupportedIntegerEncoding { encoding: 2 })
            );
            // Invalid log_vector_size outside 3..=15.
            for bad_log in [0_u8, 1, 2, 16, 31, 255] {
                let mut bad = empty_header(bad_log);
                bad[2] = bad_log;
                assert_eq!(
                    AlpDecoder::new(&bad, value_type),
                    Err(AlpError::InvalidLogVectorSize {
                        log_vector_size: bad_log,
                    })
                );
            }
            // Negative num_elements.
            for neg in [-1_i32, -100, i32::MIN] {
                let mut bad = empty_header(10);
                bad[3..7].copy_from_slice(&neg.to_le_bytes());
                assert_eq!(
                    AlpDecoder::new(&bad, value_type),
                    Err(AlpError::NegativeElementCount { count: neg })
                );
            }
            // Offset table truncated: 1 element needs 1 offset (4 bytes), only 3 bytes present.
            let mut short_offsets = empty_header(10);
            short_offsets[3..7].copy_from_slice(&1_i32.to_le_bytes());
            short_offsets.extend_from_slice(&[0_u8; 3]);
            assert_eq!(
                AlpDecoder::new(&short_offsets, value_type),
                Err(AlpError::UnexpectedEof)
            );
        }
    }

    fn decode_first(stream: &[u8], value_type: AlpValueType) -> Result<(), AlpError> {
        let mut dec = AlpDecoder::new(stream, value_type)?;
        let mut scratch = Vec::new();
        dec.decode(
            stream,
            &mut vec![0_u8; value_type.value_size()],
            &mut scratch,
        )
    }

    fn sample_valid_spec() -> AlpVectorSpec {
        AlpVectorSpec {
            exponent: 2,
            factor: 1,
            frame_of_reference: 10,
            bit_width: 4,
            deltas: vec![0, 1, 2, 3, 4, 5, 6, 7],
            exceptions: vec![(3, 0x3F80_0000)],
        }
    }

    #[test]
    fn vector_offset_and_truncation_errors() {
        for value_type in [AlpValueType::Float, AlpValueType::Double] {
            let valid_spec = sample_valid_spec();
            let valid_stream = AlpPageSpec {
                value_type,
                log_vector_size: 3,
                vectors: vec![valid_spec.clone()],
            }
            .encode();

            // 1. Offset[0] != offsets_size (4).
            let mut bad_off0 = valid_stream.clone();
            bad_off0[7..11].copy_from_slice(&5_u32.to_le_bytes());
            assert_eq!(
                decode_first(&bad_off0, value_type),
                Err(AlpError::InvalidVectorOffset {
                    vector_index: 0,
                    offset: 5,
                })
            );

            // 2. Non-monotonic offset[1] < offset[0] in a 2-vector page.
            let two_vec = AlpPageSpec {
                value_type,
                log_vector_size: 3,
                vectors: vec![valid_spec.clone(), valid_spec],
            }
            .encode();
            let mut non_mono = two_vec.clone();
            non_mono[11..15].copy_from_slice(&7_u32.to_le_bytes());
            assert_eq!(
                decode_first(&non_mono, value_type),
                Err(AlpError::InvalidVectorOffset {
                    vector_index: 1,
                    offset: 7,
                })
            );

            // 3. offset[1] > body.len().
            let mut oob_off = two_vec;
            oob_off[11..15].copy_from_slice(&999_999_u32.to_le_bytes());
            assert_eq!(
                decode_first(&oob_off, value_type),
                Err(AlpError::InvalidVectorOffset {
                    vector_index: 1,
                    offset: 999_999,
                })
            );

            // 4. Truncated vector header.
            let mut short_vec = valid_stream[..ALP_HEADER_SIZE + 4 + 3].to_vec();
            assert_eq!(
                decode_first(&short_vec, value_type),
                Err(AlpError::UnexpectedEof)
            );
            short_vec.truncate(ALP_HEADER_SIZE + 4);
            assert_eq!(
                decode_first(&short_vec, value_type),
                Err(AlpError::UnexpectedEof)
            );
        }
    }

    #[test]
    fn skip_rejects_non_monotonic_vector_offsets_across_multi_vector_skip() {
        for value_type in [AlpValueType::Float, AlpValueType::Double] {
            let value_size = value_type.value_size();
            let header_size = value_type.vector_header_size();
            let spec = sample_valid_spec();
            let three_vec = AlpPageSpec {
                value_type,
                log_vector_size: 3, // 8 elements per vector, 24 total
                vectors: vec![spec.clone(), spec.clone(), spec],
            }
            .encode();
            let offsets_size = 12_u32;
            let vec1_offset = u32::from_le_bytes(
                three_vec[ALP_HEADER_SIZE + 4..ALP_HEADER_SIZE + 8]
                    .try_into()
                    .unwrap(),
            );
            assert!(vec1_offset >= offsets_size + header_size);

            // Corrupt offset[2] to:
            // - `12` (aliases vector 0, jumping backwards past `expected_vector_offset`)
            // - `vec1_offset` (aliases vector 1, 0-byte skipped vector)
            // - `vec1_offset + header_size - 1` (too small for one skipped vector header)
            for bad_offset in [offsets_size, vec1_offset, vec1_offset + header_size - 1] {
                let mut corrupt = three_vec.clone();
                corrupt[ALP_HEADER_SIZE + 8..ALP_HEADER_SIZE + 12]
                    .copy_from_slice(&bad_offset.to_le_bytes());

                // Read all of vector 0 (`active == None`, `expected_vector_offset == vec1_offset`),
                // then skip across vector 1 to vector 2.
                let mut dec = AlpDecoder::new(&corrupt, value_type).unwrap();
                let mut scratch = Vec::new();
                let mut buf = vec![0_u8; 8 * value_size];
                dec.decode(&corrupt, &mut buf, &mut scratch).unwrap();
                assert_eq!(
                    dec.skip(&corrupt, 8),
                    Err(AlpError::InvalidVectorOffset {
                        vector_index: 2,
                        offset: bad_offset,
                    })
                );

                // Partially read vector 0 (`active == Some`, `expected_vector_offset == vec1_offset`),
                // then skip across the rest of vector 0 and all of vector 1 into vector 2.
                let mut dec_partial = AlpDecoder::new(&corrupt, value_type).unwrap();
                let mut partial_buf = vec![0_u8; 3 * value_size];
                dec_partial
                    .decode(&corrupt, &mut partial_buf, &mut scratch)
                    .unwrap();
                assert_eq!(
                    dec_partial.skip(&corrupt, 13),
                    Err(AlpError::InvalidVectorOffset {
                        vector_index: 2,
                        offset: bad_offset,
                    })
                );
            }

            // Skipping directly from element 0 (`active == None`, `next_unparsed_vector == 0`)
            // over vectors 0 and 1 to a backwards-aliasing offset[2] == 12 must also fail.
            let mut alias_from_start = three_vec;
            alias_from_start[ALP_HEADER_SIZE + 8..ALP_HEADER_SIZE + 12]
                .copy_from_slice(&offsets_size.to_le_bytes());
            let mut dec_start = AlpDecoder::new(&alias_from_start, value_type).unwrap();
            assert_eq!(
                dec_start.skip(&alias_from_start, 16),
                Err(AlpError::InvalidVectorOffset {
                    vector_index: 2,
                    offset: offsets_size,
                })
            );

            // Boundary: a valid 3-vector page where every vector is minimal (`header_size`
            // bytes, `bit_width == 0`, no exceptions) must succeed across multi-vector skips.
            let minimal_vec = AlpVectorSpec {
                exponent: 0,
                factor: 0,
                frame_of_reference: 42,
                bit_width: 0,
                deltas: vec![0; 8],
                exceptions: Vec::new(),
            };
            let minimal_page = AlpPageSpec {
                value_type,
                log_vector_size: 3,
                vectors: vec![minimal_vec.clone(), minimal_vec.clone(), minimal_vec],
            };
            let minimal_stream = minimal_page.encode();
            let expected = minimal_page.expected_bytes();
            let mut dec_min = AlpDecoder::new(&minimal_stream, value_type).unwrap();
            let mut scratch = Vec::new();
            let mut vec0 = vec![0_u8; 8 * value_size];
            let mut vec2 = vec![0_u8; 8 * value_size];
            dec_min
                .decode(&minimal_stream, &mut vec0, &mut scratch)
                .unwrap();
            dec_min.skip(&minimal_stream, 8).unwrap();
            dec_min
                .decode(&minimal_stream, &mut vec2, &mut scratch)
                .unwrap();
            assert_eq!(vec0, expected[..8 * value_size]);
            assert_eq!(vec2, expected[16 * value_size..]);
            assert_eq!(dec_min.check_values_read(), Ok(()));
        }
    }

    #[test]
    fn vector_field_and_bounds_errors() {
        for value_type in [AlpValueType::Float, AlpValueType::Double] {
            let value_size = value_type.value_size();
            let valid_stream = AlpPageSpec {
                value_type,
                log_vector_size: 3,
                vectors: vec![sample_valid_spec()],
            }
            .encode();

            // 5. InvalidExponent (> 10 for FLOAT, > 18 for DOUBLE).
            let exp_max = match value_type {
                AlpValueType::Float => 10,
                AlpValueType::Double => 18,
            };
            let mut bad_exp = valid_stream.clone();
            bad_exp[ALP_HEADER_SIZE + 4] = exp_max + 1;
            assert_eq!(
                decode_first(&bad_exp, value_type),
                Err(AlpError::InvalidExponent {
                    exponent: exp_max + 1,
                    exponent_max: exp_max,
                })
            );

            // 6. InvalidFactor (> exponent).
            let mut bad_fac = valid_stream.clone();
            bad_fac[ALP_HEADER_SIZE + 4] = 2;
            bad_fac[ALP_HEADER_SIZE + 5] = 3;
            assert_eq!(
                decode_first(&bad_fac, value_type),
                Err(AlpError::InvalidFactor {
                    factor: 3,
                    exponent: 2,
                })
            );

            // 7. TooManyExceptions (> vector_len = 8).
            let mut bad_exc_count = valid_stream.clone();
            bad_exc_count[ALP_HEADER_SIZE + 6..ALP_HEADER_SIZE + 8]
                .copy_from_slice(&9_u16.to_le_bytes());
            assert_eq!(
                decode_first(&bad_exc_count, value_type),
                Err(AlpError::TooManyExceptions {
                    exception_count: 9,
                    vector_len: 8,
                })
            );

            // 8. InvalidBitWidth (> 32 for FLOAT, > 64 for DOUBLE).
            let bw_max = match value_type {
                AlpValueType::Float => 32,
                AlpValueType::Double => 64,
            };
            let bw_offset = ALP_HEADER_SIZE + 4 + 4 + value_size;
            let mut bad_bw = valid_stream;
            bad_bw[bw_offset] = bw_max + 1;
            assert_eq!(
                decode_first(&bad_bw, value_type),
                Err(AlpError::InvalidBitWidth {
                    bit_width: bw_max + 1,
                    bit_width_max: bw_max,
                })
            );
        }
    }

    #[test]
    fn vector_size_and_value_count_errors() {
        for value_type in [AlpValueType::Float, AlpValueType::Double] {
            let value_size = value_type.value_size();
            let valid_stream = AlpPageSpec {
                value_type,
                log_vector_size: 3,
                vectors: vec![sample_valid_spec()],
            }
            .encode();

            // 9. VectorSizeMismatch (trailing byte or missing byte).
            let expected_vec_len = u32::try_from(valid_stream.len() - ALP_HEADER_SIZE - 4).unwrap();
            let mut extra_byte = valid_stream.clone();
            extra_byte.push(0);
            assert_eq!(
                decode_first(&extra_byte, value_type),
                Err(AlpError::VectorSizeMismatch {
                    expected: expected_vec_len,
                    found: expected_vec_len + 1,
                })
            );
            let short_by_one = &valid_stream[..valid_stream.len() - 1];
            assert_eq!(
                decode_first(short_by_one, value_type),
                Err(AlpError::VectorSizeMismatch {
                    expected: expected_vec_len,
                    found: expected_vec_len - 1,
                })
            );

            // 10. ExceptionOutOfBounds (position >= vector_len).
            let oob_exc = AlpPageSpec {
                value_type,
                log_vector_size: 3,
                vectors: vec![AlpVectorSpec {
                    exponent: 0,
                    factor: 0,
                    frame_of_reference: 0,
                    bit_width: 0,
                    deltas: vec![0; 5],
                    exceptions: vec![(5, 0)],
                }],
            }
            .encode();
            assert_eq!(
                decode_first(&oob_exc, value_type),
                Err(AlpError::ExceptionOutOfBounds {
                    position: 5,
                    vector_len: 5,
                })
            );

            // 11. ValueCount when asking for more values than remain.
            let mut dec = AlpDecoder::new(&valid_stream, value_type).unwrap();
            let mut scratch = Vec::new();
            assert_eq!(
                dec.decode(&valid_stream, &mut vec![0_u8; 9 * value_size], &mut scratch,),
                Err(AlpError::ValueCount {
                    value_count: 8,
                    read: 9,
                })
            );
            assert_eq!(
                dec.skip(&valid_stream, 9),
                Err(AlpError::ValueCount {
                    value_count: 8,
                    read: 9,
                })
            );
            // One value read, then a skip of `u32::MAX` more: the read is one past a
            // `u32`, which the error once saturated at `u32::MAX`.
            dec.skip(&valid_stream, 1).unwrap();
            assert_eq!(
                dec.skip(&valid_stream, u32::MAX),
                Err(AlpError::ValueCount {
                    value_count: 8,
                    read: u64::from(u32::MAX) + 1,
                })
            );
        }
    }

    #[test]
    fn two_step_decimal_multiplication_is_exact() {
        // Demonstrate a case where `((n as f64) * 10^f) * 10^-e` differs by 1 ULP from
        // `(n as f64) * 10^(f - e)` when `f > 0` and `e > f`.
        let mut found_diff_f64 = false;
        for e in 2_u8..=18 {
            for f in 1_u8..e {
                for n in [1_i64, 3, 7, 19, 123_456_789] {
                    #[expect(clippy::cast_precision_loss, reason = "testing exact ALP formula")]
                    let two_step = ((n as f64) * super::POW10_F64[usize::from(f)])
                        * super::NEG_POW10_F64[usize::from(e)];
                    #[expect(clippy::cast_precision_loss, reason = "testing exact ALP formula")]
                    let collapsed = (n as f64) * super::NEG_POW10_F64[usize::from(e - f)];
                    if two_step.to_bits() != collapsed.to_bits() {
                        found_diff_f64 = true;
                        let page = AlpPageSpec {
                            value_type: AlpValueType::Double,
                            log_vector_size: 3,
                            vectors: vec![AlpVectorSpec {
                                exponent: e,
                                factor: f,
                                frame_of_reference: n.cast_unsigned(),
                                bit_width: 0,
                                deltas: vec![0; 8],
                                exceptions: vec![],
                            }],
                        };
                        let stream = page.encode();
                        let (decoded, _) =
                            decode_in_batches(&stream, AlpValueType::Double, 0, 8).unwrap();
                        assert_eq!(decoded, page.expected_bytes());
                        assert_eq!(&decoded[..8], &two_step.to_le_bytes());
                        break;
                    }
                }
                if found_diff_f64 {
                    break;
                }
            }
            if found_diff_f64 {
                break;
            }
        }
        assert!(
            found_diff_f64,
            "expected to find at least one f64 case where 2-step != 1-step"
        );

        // Same check for f32.
        let mut found_diff_f32 = false;
        for e in 2_u8..=10 {
            for f in 1_u8..e {
                for n in [1_i32, 3, 7, 19, 123_456] {
                    #[expect(clippy::cast_precision_loss, reason = "testing exact ALP formula")]
                    let two_step = ((n as f32) * super::POW10_F32[usize::from(f)])
                        * super::NEG_POW10_F32[usize::from(e)];
                    #[expect(clippy::cast_precision_loss, reason = "testing exact ALP formula")]
                    let collapsed = (n as f32) * super::NEG_POW10_F32[usize::from(e - f)];
                    if two_step.to_bits() != collapsed.to_bits() {
                        found_diff_f32 = true;
                        let page = AlpPageSpec {
                            value_type: AlpValueType::Float,
                            log_vector_size: 3,
                            vectors: vec![AlpVectorSpec {
                                exponent: e,
                                factor: f,
                                frame_of_reference: u64::from(n.cast_unsigned()),
                                bit_width: 0,
                                deltas: vec![0; 8],
                                exceptions: vec![],
                            }],
                        };
                        let stream = page.encode();
                        let (decoded, _) =
                            decode_in_batches(&stream, AlpValueType::Float, 0, 8).unwrap();
                        assert_eq!(decoded, page.expected_bytes());
                        assert_eq!(&decoded[..4], &two_step.to_le_bytes());
                        break;
                    }
                }
                if found_diff_f32 {
                    break;
                }
            }
            if found_diff_f32 {
                break;
            }
        }
        assert!(
            found_diff_f32,
            "expected to find at least one f32 case where 2-step != 1-step"
        );
    }

    #[test]
    fn special_ieee754_bits_and_unsorted_exceptions_are_preserved() {
        let f32_specials: [u32; 8] = [
            0x7FC0_0000, // quiet NaN
            0x7FC0_DEAD, // custom NaN payload
            0xFFC0_0001, // negative NaN with payload
            0x7F80_0001, // signaling NaN
            0x7F80_0000, // +Inf
            0xFF80_0000, // -Inf
            0x8000_0000, // -0.0
            0x0000_0001, // smallest positive subnormal
        ];
        // Place exceptions in unsorted order across a 16-element vector.
        let f32_exceptions: Vec<(u16, u64)> = vec![
            (15, u64::from(f32_specials[0])),
            (0, u64::from(f32_specials[1])),
            (9, u64::from(f32_specials[2])),
            (2, u64::from(f32_specials[3])),
            (14, u64::from(f32_specials[4])),
            (7, u64::from(f32_specials[5])),
            (8, u64::from(f32_specials[6])),
            (5, u64::from(f32_specials[7])),
        ];
        let page_f32 = AlpPageSpec {
            value_type: AlpValueType::Float,
            log_vector_size: 4, // 16
            vectors: vec![AlpVectorSpec {
                exponent: 3,
                factor: 1,
                frame_of_reference: u64::from((-500_i32).cast_unsigned()),
                bit_width: 5,
                deltas: (0..16).collect(),
                exceptions: f32_exceptions,
            }],
        };
        let stream = page_f32.encode();
        let expected = page_f32.expected_bytes();
        for skip in [0, 1, 5, 7, 8, 9, 15] {
            for batch in [1, 3, 7, 8, 16] {
                let (got, _) =
                    decode_in_batches(&stream, AlpValueType::Float, skip, batch).unwrap();
                assert_eq!(
                    got,
                    expected[skip as usize * 4..],
                    "f32 skip={skip} batch={batch}"
                );
            }
        }

        let f64_specials: [u64; 8] = [
            0x7FF8_0000_0000_0000, // quiet NaN
            0x7FF8_00DE_ADBE_EF00, // custom NaN payload
            0xFFF8_0000_0000_0001, // negative NaN with payload
            0x7FF0_0000_0000_0001, // signaling NaN
            0x7FF0_0000_0000_0000, // +Inf
            0xFFF0_0000_0000_0000, // -Inf
            0x8000_0000_0000_0000, // -0.0
            0x0000_0000_0000_0001, // smallest positive subnormal
        ];
        let f64_exceptions: Vec<(u16, u64)> = vec![
            (11, f64_specials[0]),
            (1, f64_specials[1]),
            (10, f64_specials[2]),
            (0, f64_specials[3]),
            (6, f64_specials[4]),
            (9, f64_specials[5]),
            (4, f64_specials[6]),
            (12, f64_specials[7]),
        ];
        let page_f64 = AlpPageSpec {
            value_type: AlpValueType::Double,
            log_vector_size: 4, // 16, partial tail of 13
            vectors: vec![AlpVectorSpec {
                exponent: 18,
                factor: 6,
                frame_of_reference: (-1_000_000_000_000_i64).cast_unsigned(),
                bit_width: 64,
                deltas: (0_u64..13)
                    .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .collect(),
                exceptions: f64_exceptions,
            }],
        };
        let f64_stream = page_f64.encode();
        let f64_expected = page_f64.expected_bytes();
        for skip in [0, 1, 4, 7, 8, 12] {
            for batch in [1, 3, 7, 8, 13] {
                let (got, _) =
                    decode_in_batches(&f64_stream, AlpValueType::Double, skip, batch).unwrap();
                assert_eq!(
                    got,
                    f64_expected[skip as usize * 8..],
                    "f64 skip={skip} batch={batch}"
                );
            }
        }
    }

    fn arb_vector(value_type: AlpValueType, len: usize) -> impl Strategy<Value = AlpVectorSpec> {
        let exp_max = match value_type {
            AlpValueType::Float => 10_u8,
            AlpValueType::Double => 18_u8,
        };
        let bw_max = match value_type {
            AlpValueType::Float => 32_u8,
            AlpValueType::Double => 64_u8,
        };
        (0..=exp_max, 0..=bw_max, any::<u64>()).prop_flat_map(
            move |(exponent, bit_width, for_val)| {
                let mask = if bit_width == 0 {
                    0
                } else if bit_width == 64 {
                    u64::MAX
                } else {
                    (1_u64 << bit_width) - 1
                };
                let max_exc = len.min(8);
                (
                    0..=exponent,
                    proptest::collection::vec(any::<u64>().prop_map(move |v| v & mask), len),
                    proptest::collection::vec(
                        (0..u16::try_from(len).unwrap(), any::<u64>()),
                        0..=max_exc,
                    ),
                )
                    .prop_map(move |(factor, deltas, exceptions)| AlpVectorSpec {
                        exponent,
                        factor,
                        frame_of_reference: for_val,
                        bit_width,
                        deltas,
                        exceptions,
                    })
            },
        )
    }

    fn arb_page(value_type: AlpValueType) -> impl Strategy<Value = AlpPageSpec> {
        (3_u8..=6, 0_usize..=200).prop_flat_map(move |(log_vector_size, total_elems)| {
            let vector_size = 1_usize << log_vector_size;
            let mut lengths = Vec::new();
            let mut rem = total_elems;
            while rem > 0 {
                let take = rem.min(vector_size);
                lengths.push(take);
                rem -= take;
            }
            let vec_strats: Vec<_> = lengths
                .into_iter()
                .map(|len| arb_vector(value_type, len))
                .collect();
            vec_strats.prop_map(move |vectors| AlpPageSpec {
                value_type,
                log_vector_size,
                vectors,
            })
        })
    }

    #[test]
    fn large_unsorted_and_duplicate_exceptions_partial_reads_stay_linear() {
        // 4,096 elements with 4,096 reversed + duplicate exception positions, read 1 value
        // at a time. Previously O(V * E / B) (~16M inner iterations); now O(E log E + V).
        let n = 4096_u16;
        let mut exceptions = Vec::with_capacity(usize::from(n));
        // Duplicate position 7: earlier write must be overwritten by later write.
        exceptions.push((7, 0x3FF0_0000_0000_0000_u64));
        for pos in (2..n).rev() {
            exceptions.push((pos, (u64::from(pos) + 1.0_f64.to_bits())));
        }
        exceptions.push((7, 0x4024_0000_0000_0000_u64));
        let page = AlpPageSpec {
            value_type: AlpValueType::Double,
            log_vector_size: 12,
            vectors: vec![AlpVectorSpec {
                exponent: 0,
                factor: 0,
                frame_of_reference: 0,
                bit_width: 0,
                deltas: vec![0; usize::from(n)],
                exceptions,
            }],
        };
        let stream = page.encode();
        let expected = page.expected_bytes();
        let (decoded, _) = decode_in_batches(&stream, AlpValueType::Double, 0, 1).unwrap();
        assert_eq!(decoded, expected);
    }

    fn check_alp_round_trip(page: &AlpPageSpec, ops: &[(bool, u32)]) -> Result<(), TestCaseError> {
        let stream = page.encode();
        let expected = page.expected_bytes();
        let total = page.num_elements();
        let value_size = page.value_type.value_size();
        let mut dec = AlpDecoder::new(&stream, page.value_type).unwrap();
        let mut scratch = Vec::new();
        let mut pos = 0_u32;
        for &(is_skip, step) in ops {
            let take = step.min(total - pos);
            if is_skip {
                dec.skip(&stream, take).unwrap();
            } else {
                let mut buf = vec![0_u8; take as usize * value_size];
                dec.decode(&stream, &mut buf, &mut scratch).unwrap();
                let start = pos as usize * value_size;
                prop_assert_eq!(
                    &buf[..],
                    &expected[start..start + take as usize * value_size]
                );
            }
            pos += take;
            if pos == total {
                break;
            }
        }
        if pos < total {
            let rem = total - pos;
            let mut buf = vec![0_u8; rem as usize * value_size];
            dec.decode(&stream, &mut buf, &mut scratch).unwrap();
            prop_assert_eq!(&buf[..], &expected[pos as usize * value_size..]);
        }
        prop_assert_eq!(dec.check_values_read(), Ok(()));
        prop_assert_eq!(dec.size_read(), stream.len() as u64);
        Ok(())
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_alp_f32_round_trip_arbitrary_ops(
            page in arb_page(AlpValueType::Float),
            ops in proptest::collection::vec((any::<bool>(), 0_u32..40), 1..20),
        ) {
            check_alp_round_trip(&page, &ops)?;
        }

        #[test]
        fn prop_alp_f64_round_trip_arbitrary_ops(
            page in arb_page(AlpValueType::Double),
            ops in proptest::collection::vec((any::<bool>(), 0_u32..40), 1..20),
        ) {
            check_alp_round_trip(&page, &ops)?;
        }
    }

    #[test]
    fn resolve_delta_rule_handles_nan_targets_soundly() {
        use std::num::NonZeroU16;

        use super::{
            ActiveVector, ExceptionState, ScalarCompareOp, VectorDeltaRule, resolve_delta_rule,
        };
        let active = ActiveVector {
            packed_start: 0,
            exceptions_pos_start: 0,
            exceptions_val_start: 0,
            frame_of_reference: 0,
            vector_left: NonZeroU16::new(16).unwrap(),
            num_exceptions: 0,
            exceptions: ExceptionState::SortedAt(0),
            exponent: 0,
            factor: 0,
            bit_width: 4,
        };
        for op in [
            ScalarCompareOp::Eq(f32::NAN),
            ScalarCompareOp::Lt(f32::NAN),
            ScalarCompareOp::LtEq(f32::NAN),
            ScalarCompareOp::Gt(f32::NAN),
            ScalarCompareOp::GtEq(f32::NAN),
            ScalarCompareOp::Between {
                low: 0.0,
                high: f32::NAN,
            },
            ScalarCompareOp::Between {
                low: f32::NAN,
                high: 10.0,
            },
        ] {
            assert_eq!(
                resolve_delta_rule::<f32, 4>(active, op, false),
                Some(VectorDeltaRule::AllFalse)
            );
        }
        assert_eq!(
            resolve_delta_rule::<f32, 4>(active, ScalarCompareOp::NotEq(f32::NAN), false),
            Some(VectorDeltaRule::AllTrue)
        );
        assert_eq!(
            resolve_delta_rule::<f64, 8>(active, ScalarCompareOp::Lt(f64::NAN), false),
            Some(VectorDeltaRule::AllFalse)
        );
        assert_eq!(
            resolve_delta_rule::<f64, 8>(active, ScalarCompareOp::NotEq(f64::NAN), false),
            Some(VectorDeltaRule::AllTrue)
        );
    }

    #[test]
    fn eval_alp_total_order_matches_total_cmp_with_exceptions() {
        use super::ScalarCompareOp;
        use crate::primitives::BitsMut;

        let exc_f32: Vec<(u16, u64)> = vec![
            (0, u64::from(0xFFFF_FFFF_u32)),
            (3, u64::from((-f32::NAN).to_bits())),
            (7, u64::from((-0.0_f32).to_bits())),
            (11, u64::from(0.0_f32.to_bits())),
            (15, u64::from(f32::NEG_INFINITY.to_bits())),
            (19, u64::from(f32::INFINITY.to_bits())),
            (23, u64::from(f32::NAN.to_bits())),
            (27, u64::from(0x7FFF_FFFF_u32)),
        ];
        // Vector 0: monotonic bit_width=4 covering [-5.0..=10.0] with NaN / ±0.0 exceptions.
        // Vector 1: constant bit_width=0 holding +0.0 with -0.0 and -NaN exceptions.
        let page = AlpPageSpec {
            value_type: AlpValueType::Float,
            log_vector_size: 5,
            vectors: vec![
                AlpVectorSpec {
                    exponent: 0,
                    factor: 0,
                    frame_of_reference: (-5_i32).cast_unsigned().into(),
                    bit_width: 4,
                    deltas: (0..32_u64).map(|i| i % 16).collect(),
                    exceptions: exc_f32,
                },
                AlpVectorSpec {
                    exponent: 0,
                    factor: 0,
                    frame_of_reference: 0,
                    bit_width: 0,
                    deltas: vec![0; 32],
                    exceptions: vec![
                        (2, u64::from((-0.0_f32).to_bits())),
                        (5, u64::from((-f32::NAN).to_bits())),
                        (9, u64::from(f32::NAN.to_bits())),
                    ],
                },
            ],
        };
        let stream = page.encode();
        let expected_bytes = page.expected_bytes();
        let expected: Vec<f32> = expected_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();

        let ops: Vec<ScalarCompareOp<f32>> = [-f32::NAN, -0.0_f32, 0.0_f32, 3.0_f32, f32::NAN]
            .into_iter()
            .flat_map(|t| {
                [
                    ScalarCompareOp::Eq(t),
                    ScalarCompareOp::NotEq(t),
                    ScalarCompareOp::Lt(t),
                    ScalarCompareOp::LtEq(t),
                    ScalarCompareOp::Gt(t),
                    ScalarCompareOp::GtEq(t),
                ]
            })
            .chain([
                ScalarCompareOp::Between {
                    low: -f32::NAN,
                    high: -0.0_f32,
                },
                ScalarCompareOp::Between {
                    low: -0.0_f32,
                    high: -0.0_f32,
                },
                ScalarCompareOp::Between {
                    low: 0.0_f32,
                    high: -0.0_f32,
                },
                ScalarCompareOp::Between {
                    low: -0.0_f32,
                    high: f32::NAN,
                },
            ])
            .collect();

        for op in ops {
            let mut dec = AlpDecoder::new(&stream, AlpValueType::Float).unwrap();
            let mut sel = vec![0xFF_u8; expected.len().div_ceil(8)];
            let mut scratch = Vec::new();
            dec.eval_f32_total(
                &stream,
                op,
                BitsMut {
                    bytes: &mut sel,
                    bit_offset: 0,
                },
                u32::try_from(expected.len()).unwrap(),
                &mut scratch,
            )
            .unwrap();
            for (i, &val) in expected.iter().enumerate() {
                let got = (sel[i >> 3] >> (i & 7)) & 1 != 0;
                let want = op.eval_by(val, |a, b| a.total_cmp(&b));
                assert_eq!(got, want, "alp f32 total op={op:?} row={i} val={val:?}");
            }
        }
    }
}
