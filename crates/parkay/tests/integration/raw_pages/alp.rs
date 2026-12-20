//! `ALP` pages, hand-built: `FLOAT` and `DOUBLE` values, required and nullable reads and
//! skips from any row, empty and 7-byte header all-null pages, header element-count and
//! trailing-byte checks, V1 `BIT_PACKED` levels, malformed section errors, and chunks
//! whose physical type does not allow `ALP`.

use parkay::errors::AlpError;
use parkay::read::column::{Codecs, ColumnOutput, ReadError, ReadOptions, RowSelectionMut};
use parkay::read::pruning::{Predicate, Value};

use super::support::{
    CHUNK_OFFSET, CODEC_UNCOMPRESSED, ColumnSpec, LEVELS, TYPE_DOUBLE, TYPE_FLOAT, pack_lsb_u64,
    v2_values_page, wrap_raw_chunk,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AlpType {
    Float,
    Double,
}

impl AlpType {
    const fn value_size(self) -> usize {
        match self {
            Self::Float => 4,
            Self::Double => 8,
        }
    }

    const fn physical_type(self) -> i32 {
        match self {
            Self::Float => TYPE_FLOAT,
            Self::Double => TYPE_DOUBLE,
        }
    }
}

struct AlpVectorSpec {
    exponent: u8,
    factor: u8,
    frame_of_reference: u64,
    bit_width: u8,
    deltas: Vec<u64>,
    exceptions: Vec<(u16, u64)>,
}

impl AlpVectorSpec {
    fn encode(&self, value_type: AlpType) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(self.exponent);
        out.push(self.factor);
        let num_exceptions = u16::try_from(self.exceptions.len()).unwrap();
        out.extend_from_slice(&num_exceptions.to_le_bytes());
        match value_type {
            AlpType::Float => {
                let for_u32 = u32::try_from(self.frame_of_reference).unwrap();
                out.extend_from_slice(&for_u32.to_le_bytes());
            }
            AlpType::Double => {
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
                AlpType::Float => {
                    let bits_u32 = u32::try_from(bits).unwrap();
                    out.extend_from_slice(&bits_u32.to_le_bytes());
                }
                AlpType::Double => {
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
        }
        out
    }
}

struct AlpPageSpec {
    value_type: AlpType,
    log_vector_size: u8,
    vectors: Vec<AlpVectorSpec>,
}

impl AlpPageSpec {
    fn from_raw_f32(values: &[u32], log_vector_size: u8) -> Self {
        let vector_size = 1_usize << log_vector_size;
        let vectors = values
            .chunks(vector_size)
            .map(|chunk| AlpVectorSpec {
                exponent: 0,
                factor: 0,
                frame_of_reference: 0,
                bit_width: 0,
                deltas: vec![0; chunk.len()],
                exceptions: chunk
                    .iter()
                    .enumerate()
                    .map(|(i, &bits)| (u16::try_from(i).unwrap(), u64::from(bits)))
                    .collect(),
            })
            .collect();
        Self {
            value_type: AlpType::Float,
            log_vector_size,
            vectors,
        }
    }

    fn from_raw_f64(values: &[u64], log_vector_size: u8) -> Self {
        let vector_size = 1_usize << log_vector_size;
        let vectors = values
            .chunks(vector_size)
            .map(|chunk| AlpVectorSpec {
                exponent: 0,
                factor: 0,
                frame_of_reference: 0,
                bit_width: 0,
                deltas: vec![0; chunk.len()],
                exceptions: chunk
                    .iter()
                    .enumerate()
                    .map(|(i, &bits)| (u16::try_from(i).unwrap(), bits))
                    .collect(),
            })
            .collect();
        Self {
            value_type: AlpType::Double,
            log_vector_size,
            vectors,
        }
    }

    fn encode(&self) -> Vec<u8> {
        let total: usize = self.vectors.iter().map(|v| v.deltas.len()).sum();
        let num_elements = i32::try_from(total).unwrap();
        let encoded_vectors: Vec<Vec<u8>> = self
            .vectors
            .iter()
            .map(|v| v.encode(self.value_type))
            .collect();
        let offsets_size = u32::try_from(encoded_vectors.len() * 4).unwrap();

        let mut out = Vec::new();
        out.push(0); // ALP compression mode
        out.push(0); // FOR+BitPack integer encoding
        out.push(self.log_vector_size);
        out.extend_from_slice(&num_elements.to_le_bytes());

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
}

fn empty_alp_header(log_vector_size: u8) -> Vec<u8> {
    vec![0, 0, log_vector_size, 0, 0, 0, 0]
}

/// `ALP` in `parquet.thrift`.
const ALP_ENCODING: i32 = 10;

/// A version 2 `ALP` page of `value_count` rows, `null_count` of them null, whose levels
/// are `levels` and whose values section is `stream`, stored as they are.
fn alp_v2_page(value_count: i32, null_count: i32, levels: &[u8], stream: &[u8]) -> Vec<u8> {
    v2_values_page(value_count, null_count, ALP_ENCODING, levels, stream)
}

/// Reads the one page of `chunk`, `value_count` rows of `value_type`, skipping `skip`
/// rows first, then reading in batches of `batch` into one output: raw IEEE-754 bytes
/// per valid row, `None` per null row.
fn read_alp(
    chunk: &[u8],
    value_type: AlpType,
    value_count: u32,
    nullable: bool,
    skip: u32,
    batch: u32,
    codec: i32,
) -> Result<Vec<Option<Vec<u8>>>, ReadError> {
    let size = value_type.value_size();
    let spec = ColumnSpec::new(value_type.physical_type())
        .nullable(nullable)
        .codec(codec);
    let raw = wrap_raw_chunk(chunk, u64::from(value_count), spec);
    let mut reader = raw.reader(ReadOptions::new());
    let bytes = raw.bytes();
    assert_eq!(
        reader.skip(bytes, &mut Codecs::new(), skip)?.row_count(),
        skip
    );
    let row_count = value_count - skip;
    let mut values = vec![0xA5_u8; row_count as usize * size];
    let mut validity = vec![0xA5_u8; (row_count as usize).div_ceil(8)];
    let mut output = ColumnOutput::new(&mut values);
    if nullable {
        output = output.with_validity(&mut validity);
    }
    let mut codecs = Codecs::new();
    while output.row_count() < row_count {
        let asked = batch.min(row_count - output.row_count());
        let progress = reader.read(bytes, &mut codecs, &mut output, asked)?;
        assert_eq!(progress.row_count(), asked);
    }
    Ok((0..row_count as usize)
        .map(|row| {
            let valid = !nullable || (validity[row / 8] >> (row % 8)) & 1 == 1;
            valid.then(|| values[row * size..(row + 1) * size].to_vec())
        })
        .collect())
}

const fn alp_error(source: AlpError) -> ReadError {
    ReadError::Page {
        offset: CHUNK_OFFSET,
        source: parkay::read::column::PageReadError::Alp(source),
    }
}

#[test]
fn alp_pages_read_and_skip_from_any_row() {
    let f32_raw: [u32; 10] = [
        0.0_f32.to_bits(),
        (-0.0_f32).to_bits(),
        1.25_f32.to_bits(),
        (-42.5_f32).to_bits(),
        0x7FC0_DEAD, // custom NaN payload
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        1e-40_f32.to_bits(), // subnormal
        std::f32::consts::PI.to_bits(),
        0xFFC0_0001, // negative NaN with payload
    ];
    let f64_raw: [u64; 10] = [
        0.0_f64.to_bits(),
        (-0.0_f64).to_bits(),
        1.25_f64.to_bits(),
        (-42.5_f64).to_bits(),
        0x7FF8_00DE_ADBE_EF00,
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        5e-324_f64.to_bits(), // smallest subnormal
        std::f64::consts::PI.to_bits(),
        0xFFF8_0000_0000_0001,
    ];

    let cases = [
        (
            AlpType::Float,
            AlpPageSpec::from_raw_f32(&f32_raw, 3).encode(),
            AlpPageSpec::from_raw_f32(&f32_raw[..5], 3).encode(),
            f32_raw
                .iter()
                .map(|b| b.to_le_bytes().to_vec())
                .collect::<Vec<_>>(),
        ),
        (
            AlpType::Double,
            AlpPageSpec::from_raw_f64(&f64_raw, 3).encode(),
            AlpPageSpec::from_raw_f64(&f64_raw[..5], 3).encode(),
            f64_raw
                .iter()
                .map(|b| b.to_le_bytes().to_vec())
                .collect::<Vec<_>>(),
        ),
    ];

    for (value_type, req_stream, null_stream, expected_req) in cases {
        let required = alp_v2_page(10, 0, &[], &req_stream);
        let nullable = alp_v2_page(10, 5, &LEVELS, &null_stream);
        let nullable_rows: Vec<Option<Vec<u8>>> = (0..10)
            .map(|row| (row % 2 == 0).then(|| expected_req[row / 2].clone()))
            .collect();
        let required_rows: Vec<Option<Vec<u8>>> = expected_req.iter().cloned().map(Some).collect();

        for skip in [0, 1, 4, 8, 9] {
            for batch in [1, 3, 10] {
                assert_eq!(
                    read_alp(
                        &required,
                        value_type,
                        10,
                        false,
                        skip,
                        batch,
                        CODEC_UNCOMPRESSED
                    ),
                    Ok(required_rows[skip as usize..].to_vec()),
                    "{value_type:?} required skip={skip} batch={batch}"
                );
                assert_eq!(
                    read_alp(
                        &nullable,
                        value_type,
                        10,
                        true,
                        skip,
                        batch,
                        CODEC_UNCOMPRESSED
                    ),
                    Ok(nullable_rows[skip as usize..].to_vec()),
                    "{value_type:?} nullable skip={skip} batch={batch}"
                );
            }
        }
    }
}

#[test]
fn all_null_pages_accept_empty_and_zero_header_and_reject_trailing_bytes() {
    // RLE run of 6 zeros (all null).
    let all_null_levels = [12_u8, 0];
    for value_type in [AlpType::Float, AlpType::Double] {
        // 0-byte values section.
        let empty_section = alp_v2_page(6, 6, &all_null_levels, &[]);
        assert_eq!(
            read_alp(
                &empty_section,
                value_type,
                6,
                true,
                0,
                6,
                CODEC_UNCOMPRESSED
            ),
            Ok(vec![None; 6])
        );

        // 7-byte ALP header with num_elements == 0 (what arrow-rs writes).
        let zero_header = alp_v2_page(6, 6, &all_null_levels, &empty_alp_header(10));
        assert_eq!(
            read_alp(&zero_header, value_type, 6, true, 0, 6, CODEC_UNCOMPRESSED),
            Ok(vec![None; 6])
        );
        // Also works when skipping rows in an all-null page.
        assert_eq!(
            read_alp(&zero_header, value_type, 6, true, 4, 2, CODEC_UNCOMPRESSED),
            Ok(vec![None; 2])
        );

        // Trailing bytes past the 7-byte header must fail ValuesSize.
        let mut with_trailing = empty_alp_header(10);
        with_trailing.push(0xFF);
        let trailing_page = alp_v2_page(6, 6, &all_null_levels, &with_trailing);
        assert_eq!(
            read_alp(
                &trailing_page,
                value_type,
                6,
                true,
                0,
                6,
                CODEC_UNCOMPRESSED
            ),
            Err(ReadError::Page {
                offset: CHUNK_OFFSET,
                source: parkay::read::column::PageReadError::ValuesSize {
                    values: 6,
                    expected: 7,
                    found: 8,
                },
            })
        );
    }
}

#[test]
fn alp_value_count_is_held_to_the_pages_values() {
    let f32_type = AlpType::Float;
    let count_error =
        |value_count, read| Err(alp_error(AlpError::ValueCount { value_count, read }));
    let vals: Vec<u32> = (0_u16..11).map(|i| f32::from(i).to_bits()).collect();

    // Required page with too few or too many ALP values: checked at page open.
    let short_req = alp_v2_page(
        10,
        0,
        &[],
        &AlpPageSpec::from_raw_f32(&vals[..9], 3).encode(),
    );
    assert_eq!(
        read_alp(&short_req, f32_type, 10, false, 0, 10, CODEC_UNCOMPRESSED),
        count_error(9, 10)
    );
    let long_req = alp_v2_page(
        10,
        0,
        &[],
        &AlpPageSpec::from_raw_f32(&vals[..11], 3).encode(),
    );
    assert_eq!(
        read_alp(&long_req, f32_type, 10, false, 0, 10, CODEC_UNCOMPRESSED),
        count_error(11, 10)
    );

    // All-null page whose ALP header declares 1 value: rejected at page open.
    let all_null_levels = [20_u8, 0];
    let non_empty_null = alp_v2_page(
        10,
        10,
        &all_null_levels,
        &AlpPageSpec::from_raw_f32(&vals[..1], 3).encode(),
    );
    assert_eq!(
        read_alp(
            &non_empty_null,
            f32_type,
            10,
            true,
            0,
            10,
            CODEC_UNCOMPRESSED
        ),
        count_error(1, 0)
    );

    // Nullable mixed page (`LEVELS` has 5 valid rows): too few values fails when the 5th
    // valid value is requested; too many values fails at page end.
    let short_mixed = alp_v2_page(
        10,
        5,
        &LEVELS,
        &AlpPageSpec::from_raw_f32(&vals[..4], 3).encode(),
    );
    assert_eq!(
        read_alp(&short_mixed, f32_type, 10, true, 0, 10, CODEC_UNCOMPRESSED),
        count_error(4, 5)
    );
    let long_mixed = alp_v2_page(
        10,
        5,
        &LEVELS,
        &AlpPageSpec::from_raw_f32(&vals[..6], 3).encode(),
    );
    assert_eq!(
        read_alp(&long_mixed, f32_type, 10, true, 0, 10, CODEC_UNCOMPRESSED),
        count_error(6, 5)
    );
}

#[test]
fn malformed_alp_sections_surface_as_read_error_alp() {
    // Bad compression mode in header.
    let mut bad_hdr = empty_alp_header(10);
    bad_hdr[0] = 7;
    let page = alp_v2_page(4, 0, &[], &bad_hdr);
    assert_eq!(
        read_alp(&page, AlpType::Float, 4, false, 0, 4, CODEC_UNCOMPRESSED),
        Err(alp_error(AlpError::UnsupportedCompressionMode { mode: 7 }))
    );

    // Out-of-bounds exception position inside a vector.
    let bad_exc = AlpPageSpec {
        value_type: AlpType::Double,
        log_vector_size: 3,
        vectors: vec![AlpVectorSpec {
            exponent: 0,
            factor: 0,
            frame_of_reference: 0,
            bit_width: 0,
            deltas: vec![0; 4],
            exceptions: vec![(4, 0)],
        }],
    }
    .encode();
    let exc_page = alp_v2_page(4, 0, &[], &bad_exc);
    assert_eq!(
        read_alp(
            &exc_page,
            AlpType::Double,
            4,
            false,
            0,
            4,
            CODEC_UNCOMPRESSED
        ),
        Err(alp_error(AlpError::ExceptionOutOfBounds {
            position: 4,
            vector_len: 4,
        }))
    );
}

fn build_multi_vector_alp_f32() -> Vec<u8> {
    // 6 vectors of 64 elements (384 values total, log_vector_size = 6):
    // V0: negative range [-10.0 .. -3.7] (exponent=1, factor=0, for=-100, bw=6), no exceptions
    // V1: high range [100.0 .. 163.0] (exponent=0, factor=0, for=100, bw=6), no exceptions
    // V2: mid range [0.00 .. 0.63] (exponent=2, factor=0, for=0, bw=6), sorted NaN/-0.0/+Inf exceptions
    // V3: unsorted & duplicate last-write-wins exceptions on constant vector (bw=0, val=5.0)
    // V4: factor > 0 (exponent=3, factor=1, for=-10, bw=5) -> [-0.10, -0.09, ..., +0.21]
    // V5: wrapping FOR (i32::MAX - 5, bw=4) exercising decoded fallback
    let deltas_64: Vec<u64> = (0..64).collect();
    AlpPageSpec {
        value_type: AlpType::Float,
        log_vector_size: 6,
        vectors: vec![
            AlpVectorSpec {
                exponent: 1,
                factor: 0,
                frame_of_reference: u64::from((-100_i32).cast_unsigned()),
                bit_width: 6,
                deltas: deltas_64.clone(),
                exceptions: vec![],
            },
            AlpVectorSpec {
                exponent: 0,
                factor: 0,
                frame_of_reference: 100,
                bit_width: 6,
                deltas: deltas_64.clone(),
                exceptions: vec![],
            },
            AlpVectorSpec {
                exponent: 2,
                factor: 0,
                frame_of_reference: 0,
                bit_width: 6,
                deltas: deltas_64,
                exceptions: vec![
                    (3, u64::from(f32::NAN.to_bits())),
                    (17, u64::from((-0.0_f32).to_bits())),
                    (40, u64::from(f32::INFINITY.to_bits())),
                    (63, u64::from(f32::NEG_INFINITY.to_bits())),
                ],
            },
            AlpVectorSpec {
                exponent: 0,
                factor: 0,
                frame_of_reference: 5,
                bit_width: 0,
                deltas: vec![0; 64],
                exceptions: vec![
                    (30, u64::from(5.0_f32.to_bits())),
                    (5, u64::from(f32::NAN.to_bits())),
                    (30, u64::from(99.0_f32.to_bits())), // duplicate position: last-write-wins
                    (12, u64::from((-5.0_f32).to_bits())),
                ],
            },
            AlpVectorSpec {
                exponent: 3,
                factor: 1,
                frame_of_reference: u64::from((-10_i32).cast_unsigned()),
                bit_width: 5,
                deltas: (0..64).map(|i| i % 32).collect(),
                exceptions: vec![],
            },
            AlpVectorSpec {
                exponent: 0,
                factor: 0,
                frame_of_reference: u64::from((i32::MAX - 5).cast_unsigned()),
                bit_width: 4,
                deltas: (0..64).map(|i| i % 16).collect(),
                exceptions: vec![(1, u64::from(0.0_f32.to_bits()))],
            },
        ],
    }
    .encode()
}

fn build_multi_vector_alp_f64() -> Vec<u8> {
    let deltas_64: Vec<u64> = (0..64).collect();
    AlpPageSpec {
        value_type: AlpType::Double,
        log_vector_size: 6,
        vectors: vec![
            AlpVectorSpec {
                exponent: 2,
                factor: 0,
                frame_of_reference: (-500_i64).cast_unsigned(),
                bit_width: 6,
                deltas: deltas_64.clone(),
                exceptions: vec![],
            },
            AlpVectorSpec {
                exponent: 0,
                factor: 0,
                frame_of_reference: 1000,
                bit_width: 6,
                deltas: deltas_64.clone(),
                exceptions: vec![],
            },
            AlpVectorSpec {
                exponent: 3,
                factor: 1,
                frame_of_reference: (-20_i64).cast_unsigned(),
                bit_width: 6,
                deltas: deltas_64,
                exceptions: vec![
                    (45, (-0.0_f64).to_bits()),
                    (2, f64::NAN.to_bits()),
                    (45, 0.25_f64.to_bits()), // duplicate position
                ],
            },
            AlpVectorSpec {
                exponent: 0,
                factor: 0,
                frame_of_reference: (i64::MAX - 3).cast_unsigned(),
                bit_width: 3,
                deltas: (0..64).map(|i| i % 8).collect(),
                exceptions: vec![],
            },
        ],
    }
    .encode()
}

fn assert_alp_pushdown_matches_materialized(
    page_bytes: &[u8],
    value_type: AlpType,
    row_count: u32,
    nullable: bool,
    initial_mask: &[u8],
    predicates: &[Predicate<'_>],
) {
    let spec = ColumnSpec::new(value_type.physical_type())
        .nullable(nullable)
        .codec(CODEC_UNCOMPRESSED);
    let raw = wrap_raw_chunk(page_bytes, u64::from(row_count), spec);
    let bytes = raw.bytes();
    let mut reader = raw.reader(ReadOptions::new().with_encoded_pushdown(true));
    let mut codecs = Codecs::new();
    for pred in predicates {
        let mut mask_on = initial_mask.to_vec();
        let mut mask_off = initial_mask.to_vec();
        let mut sel_on = RowSelectionMut::new(&mut mask_on, row_count).unwrap();
        let mut sel_off = RowSelectionMut::new(&mut mask_off, row_count).unwrap();

        reader.begin(
            &raw.chunk,
            &parkay::Limits::new(),
            ReadOptions::new().with_encoded_pushdown(true),
        );
        let prog_on = reader
            .filter(bytes, &mut codecs, pred, &mut sel_on)
            .unwrap();

        reader.begin(
            &raw.chunk,
            &parkay::Limits::new(),
            ReadOptions::new().with_encoded_pushdown(false),
        );
        let prog_off = reader
            .filter(bytes, &mut codecs, pred, &mut sel_off)
            .unwrap();

        assert_eq!(prog_on.rows_consumed(), row_count, "{pred:?}");
        assert_eq!(prog_off.rows_consumed(), row_count, "{pred:?}");
        assert_eq!(prog_on.rows_matched(), prog_off.rows_matched(), "{pred:?}");
        assert_eq!(mask_on, mask_off, "bitmask mismatch for {pred:?}");
    }
}

#[test]
fn alp_encoded_pushdown_matches_materialized_f32_and_f64() {
    let f32_section = build_multi_vector_alp_f32();
    let f32_page = alp_v2_page(384, 0, &[], &f32_section);
    let f32_in = [Value::Float(5.0), Value::Float(105.0), Value::Float(0.0)];
    let f32_preds = [
        Predicate::Eq(Value::Float(0.0)),
        Predicate::Eq(Value::Float(-0.0)),
        Predicate::Eq(Value::Float(5.0)),
        Predicate::Eq(Value::Float(99.0)),
        Predicate::Eq(Value::Float(f32::NAN)),
        Predicate::NotEq(Value::Float(5.0)),
        Predicate::NotEq(Value::Float(f32::NAN)),
        Predicate::Lt(Value::Float(0.0)),
        Predicate::LtEq(Value::Float(0.25)),
        Predicate::Gt(Value::Float(0.25)),
        Predicate::GtEq(Value::Float(100.0)),
        Predicate::Between {
            low: Value::Float(-5.0),
            high: Value::Float(10.0),
        },
        Predicate::In(&f32_in),
    ];
    let full_384 = vec![0xFF_u8; 384_usize.div_ceil(8)];
    assert_alp_pushdown_matches_materialized(
        &f32_page,
        AlpType::Float,
        384,
        false,
        &full_384,
        &f32_preds,
    );

    // Sparse incoming selection with whole unselected vectors (rows 64..128 and 192..256 = 0).
    let mut sparse_384 = vec![0_u8; 384_usize.div_ceil(8)];
    for r in (0..64).chain(128..192).chain(256..384).step_by(3) {
        sparse_384[r / 8] |= 1_u8 << (r % 8);
    }
    assert_alp_pushdown_matches_materialized(
        &f32_page,
        AlpType::Float,
        384,
        false,
        &sparse_384,
        &f32_preds,
    );

    let f64_section = build_multi_vector_alp_f64();
    let f64_page = alp_v2_page(256, 0, &[], &f64_section);
    let f64_in = [Value::Double(-4.5), Value::Double(1010.0)];
    let f64_preds = [
        Predicate::Eq(Value::Double(0.0)),
        Predicate::Eq(Value::Double(0.25)),
        Predicate::NotEq(Value::Double(0.25)),
        Predicate::Lt(Value::Double(0.0)),
        Predicate::LtEq(Value::Double(0.25)),
        Predicate::Gt(Value::Double(0.25)),
        Predicate::GtEq(Value::Double(1000.0)),
        Predicate::Between {
            low: Value::Double(-4.8),
            high: Value::Double(0.3),
        },
        Predicate::In(&f64_in),
    ];
    let full_256 = vec![0xFF_u8; 256_usize.div_ceil(8)];
    assert_alp_pushdown_matches_materialized(
        &f64_page,
        AlpType::Double,
        256,
        false,
        &full_256,
        &f64_preds,
    );
}

#[test]
fn alp_encoded_pushdown_nullable_mixed_blocks_straddling_vectors() {
    // 512 nullable rows with alternating valid/null pattern (256 valid values -> 4 vectors of 64).
    // Bit-packed 1-bit definition levels: header = ((512 / 8) << 1) | 1 = 129 -> varint [0x81, 0x01],
    // followed by 64 bytes of 0b0101_0101 (256 valid rows, 256 nulls).
    let mut def_levels = vec![0x81_u8, 0x01];
    def_levels.resize(2 + 64, 0x55);
    let f64_section = build_multi_vector_alp_f64();
    let page = alp_v2_page(512, 256, &def_levels, &f64_section);
    let preds = [
        Predicate::Eq(Value::Double(0.25)),
        Predicate::NotEq(Value::Double(0.25)),
        Predicate::Lt(Value::Double(0.0)),
        Predicate::GtEq(Value::Double(1000.0)),
        Predicate::Between {
            low: Value::Double(-4.8),
            high: Value::Double(0.3),
        },
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];
    let mut sparse_512 = vec![0_u8; 512_usize.div_ceil(8)];
    for r in (0..256).chain(384..512) {
        sparse_512[r / 8] |= 1_u8 << (r % 8);
    }
    assert_alp_pushdown_matches_materialized(
        &page,
        AlpType::Double,
        512,
        true,
        &sparse_512,
        &preds,
    );
}
