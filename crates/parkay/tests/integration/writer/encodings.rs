//! Step 11c integration tests: all Parquet value encodings (`RLE` booleans,
//! `BYTE_STREAM_SPLIT`, `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`,
//! `DELTA_BYTE_ARRAY`, and Parquet 2.14 `ALP`), `EncodingPolicy::Auto` profile selection,
//! ALP page-level fallback, and V2 incompressible skip/backoff.

use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, Request};
use parkay::schema::{LeafSpec, SchemaBuilder};
use parkay::types::{Encoding, LogicalType, PhysicalType, Repetition};
use parkay::write::{
    BitSlice, ColumnInput, ColumnWriterOptions, CompatibilityProfile, Compression, EncodingPolicy,
    PageVersion, ValidityInput, ValuesInput, WriterOptions, ZstdLevel,
};

use super::{assert_matches_arrow_rs, open_parkay, read_parkay_column, write_file};

fn pack_byte_array32(items: &[&[u8]]) -> (Vec<u8>, Vec<u8>) {
    let mut values = Vec::new();
    let mut offsets = Vec::with_capacity((items.len() + 1) * 4);
    offsets.extend_from_slice(&0_i32.to_le_bytes());
    for item in items {
        values.extend_from_slice(item);
        offsets.extend_from_slice(&(values.len() as u32).cast_signed().to_le_bytes());
    }
    (values, offsets)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive explicit-encoding dual-oracle across V1 and V2"
)]
fn all_encodings_explicit_v1_and_v2_dual_oracle() {
    let schema = SchemaBuilder::new("all_encodings")
        .add_leaf(LeafSpec::new(
            "bool_rle",
            PhysicalType::Boolean,
            Repetition::Optional,
        ))
        .add_leaf(LeafSpec::new(
            "i32_delta",
            PhysicalType::Int32,
            Repetition::Optional,
        ))
        .add_leaf(LeafSpec::new(
            "i64_delta",
            PhysicalType::Int64,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "f32_bss",
            PhysicalType::Float,
            Repetition::Optional,
        ))
        .add_leaf(LeafSpec::new(
            "f64_bss",
            PhysicalType::Double,
            Repetition::Required,
        ))
        .add_leaf(
            LeafSpec::new(
                "flba16_bss",
                PhysicalType::FixedLenByteArray,
                Repetition::Required,
            )
            .with_type_length(16),
        )
        .add_leaf(
            LeafSpec::new("str_dlba", PhysicalType::ByteArray, Repetition::Optional)
                .with_logical_type(LogicalType::String),
        )
        .add_leaf(
            LeafSpec::new("str_dba", PhysicalType::ByteArray, Repetition::Required)
                .with_logical_type(LogicalType::String),
        )
        .add_leaf(
            LeafSpec::new(
                "flba16_dba",
                PhysicalType::FixedLenByteArray,
                Repetition::Required,
            )
            .with_type_length(16),
        )
        .add_leaf(LeafSpec::new(
            "f32_alp",
            PhysicalType::Float,
            Repetition::Optional,
        ))
        .add_leaf(LeafSpec::new(
            "f64_alp",
            PhysicalType::Double,
            Repetition::Required,
        ))
        .build()
        .unwrap();

    // Choose 1,037 rows so ALP exercises a full 1,024-element vector + a 13-element partial
    // tail vector (not a multiple of 8!), and DELTA exercises multi-block + partial last block.
    let n = 1_037_usize;
    let mut val_buf = vec![0_u8; n.div_ceil(8)];
    let mut bool_buf = vec![0_u8; n.div_ceil(8)];
    for i in 0..n {
        if i % 7 != 0 {
            val_buf[i >> 3] |= 1 << (i & 7);
        }
        if (i / 25) % 2 == 0 {
            bool_buf[i >> 3] |= 1 << (i & 7);
        }
    }
    let val_bits = BitSlice::new(&val_buf, 0, n).unwrap();
    let bool_bits = BitSlice::new(&bool_buf, 0, n).unwrap();

    // INT32 with extreme wrapping deltas (`i32::MIN` <-> `i32::MAX`) + monotonic runs.
    let n_u32 = 1_037_u32;
    let i32_bytes: Vec<u8> = (0..n_u32)
        .flat_map(|i| {
            let v: i32 = match i {
                0 | 2 => i32::MIN,
                1 => i32::MAX,
                3 => 0,
                _ => i.cast_signed() * 13 - 500,
            };
            v.to_le_bytes()
        })
        .collect();

    // INT64 with extreme wrapping deltas (`i64::MIN` <-> `i64::MAX`) + constant-stride block.
    let i64_bytes: Vec<u8> = (0..n_u32)
        .flat_map(|i| {
            let ii = i64::from(i);
            let v: i64 = match i {
                0 | 2 => i64::MAX,
                1 => i64::MIN,
                3..=200 => ii * 100, // constant delta = 100 (bit_width = 0 miniblocks)
                _ => 1_700_000_000_000 + ii * 1000 + ((ii * 17) % 23),
            };
            v.to_le_bytes()
        })
        .collect();

    // FLOAT with clean decimal values + `-0.0`, `+0.0`, `NaN` (custom payload), `±Inf`, subnormal.
    let f32_bytes: Vec<u8> = (0..n_u32)
        .flat_map(|i| {
            let bits: u32 = match i {
                1 => (-0.0_f32).to_bits(),
                2 => 0.0_f32.to_bits(),
                3 => 0x7FC0_1234, // custom quiet NaN payload
                4 => f32::INFINITY.to_bits(),
                5 => f32::NEG_INFINITY.to_bits(),
                6 => f32::from_bits(1).to_bits(), // smallest positive subnormal
                _ => (f32::from(i as u16) * 0.01 - 5.0).to_bits(),
            };
            bits.to_le_bytes()
        })
        .collect();

    // DOUBLE with clean decimal prices + special IEEE-754 bit patterns.
    let f64_bytes: Vec<u8> = (0..n_u32)
        .flat_map(|i| {
            let bits: u64 = match i {
                0 => (-0.0_f64).to_bits(),
                1 => 0.0_f64.to_bits(),
                2 => 0x7FF8_0000_DEAD_BEEF, // custom quiet NaN payload
                3 => f64::INFINITY.to_bits(),
                4 => f64::NEG_INFINITY.to_bits(),
                5 => f64::from_bits(1).to_bits(), // subnormal
                _ => ((f64::from(i) - 500.0) / 100.0).to_bits(),
            };
            bits.to_le_bytes()
        })
        .collect();

    // FLBA(16) with shared 12-byte prefix.
    let flba16_bytes: Vec<u8> = (0..n)
        .flat_map(|i| {
            let mut b = [0xAB_u8; 16];
            b[12..16].copy_from_slice(&(i as u32).to_be_bytes());
            b
        })
        .collect();

    // Sorted URLs with heavy shared prefixes (plus empty string at i == 0).
    let urls: Vec<String> = (0..n)
        .map(|i| {
            if i == 0 {
                String::new()
            } else {
                format!(
                    "https://api.parkay.dev/v1/tables/orders/partition={:04}/part-{:05}.parquet",
                    i / 16,
                    i
                )
            }
        })
        .collect();
    let url_refs: Vec<&[u8]> = urls.iter().map(String::as_bytes).collect();
    let (str_vals, str_offs) = pack_byte_array32(&url_refs);

    let inputs = [
        ColumnInput::nullable(
            ValuesInput::Bitmap(bool_bits),
            ValidityInput::Bitmap(val_bits),
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::Fixed {
                values: &i32_bytes,
                value_size: 4,
            },
            ValidityInput::Bitmap(val_bits),
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &i64_bytes,
                value_size: 8,
            },
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::Fixed {
                values: &f32_bytes,
                value_size: 4,
            },
            ValidityInput::Bitmap(val_bits),
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &f64_bytes,
                value_size: 8,
            },
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &flba16_bytes,
                value_size: 16,
            },
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::ByteArray32 {
                values: &str_vals,
                offsets: &str_offs,
            },
            ValidityInput::Bitmap(val_bits),
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::ByteArray32 {
                values: &str_vals,
                offsets: &str_offs,
            },
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &flba16_bytes,
                value_size: 16,
            },
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::Fixed {
                values: &f32_bytes,
                value_size: 4,
            },
            ValidityInput::Bitmap(val_bits),
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &f64_bytes,
                value_size: 8,
            },
            n as u32,
        ),
    ];

    for page_version in [PageVersion::V1, PageVersion::V2] {
        let options = WriterOptions::from_profile(CompatibilityProfile::Compact)
            .with_page_version(page_version)
            .with_dictionary_enabled(false)
            .with_column_options(
                0,
                ColumnWriterOptions::new().with_encoding(EncodingPolicy::Explicit(Encoding::Rle)),
            )
            .with_column_options(
                1,
                ColumnWriterOptions::new()
                    .with_encoding(EncodingPolicy::Explicit(Encoding::DeltaBinaryPacked)),
            )
            .with_column_options(
                2,
                ColumnWriterOptions::new()
                    .with_encoding(EncodingPolicy::Explicit(Encoding::DeltaBinaryPacked)),
            )
            .with_column_options(
                3,
                ColumnWriterOptions::new()
                    .with_encoding(EncodingPolicy::Explicit(Encoding::ByteStreamSplit)),
            )
            .with_column_options(
                4,
                ColumnWriterOptions::new()
                    .with_encoding(EncodingPolicy::Explicit(Encoding::ByteStreamSplit)),
            )
            .with_column_options(
                5,
                ColumnWriterOptions::new()
                    .with_encoding(EncodingPolicy::Explicit(Encoding::ByteStreamSplit)),
            )
            .with_column_options(
                6,
                ColumnWriterOptions::new()
                    .with_encoding(EncodingPolicy::Explicit(Encoding::DeltaLengthByteArray)),
            )
            .with_column_options(
                7,
                ColumnWriterOptions::new()
                    .with_encoding(EncodingPolicy::Explicit(Encoding::DeltaByteArray)),
            )
            .with_column_options(
                8,
                ColumnWriterOptions::new()
                    .with_encoding(EncodingPolicy::Explicit(Encoding::DeltaByteArray)),
            )
            .with_column_options(
                9,
                ColumnWriterOptions::new().with_encoding(EncodingPolicy::Explicit(Encoding::Alp)),
            )
            .with_column_options(
                10,
                ColumnWriterOptions::new().with_encoding(EncodingPolicy::Explicit(Encoding::Alp)),
            );

        let bytes = write_file(&schema, &options, &[(&inputs, n as u64)]).unwrap();

        // Columns 0..9: dual-reader oracle (both `parkay::read` AND `arrow-rs`).
        for col in 0..9 {
            let pk = read_parkay_column(&bytes, 0, col);
            assert_eq!(pk.rows.len(), n);
            assert_matches_arrow_rs(&bytes, 0, col as usize, &pk);
        }

        // Columns 9..11 (Parquet 2.14 ALP): verify bit-exact `.to_bits()` round-trip through
        // `parkay::read` (including `-0.0`, custom NaN payload, subnormals, and partial vector).
        let pk_f32 = read_parkay_column(&bytes, 0, 9);
        assert_eq!(pk_f32.rows.len(), n);
        for i in 0..n {
            if i % 7 != 0 {
                assert_eq!(
                    pk_f32.rows[i].as_deref(),
                    Some(&f32_bytes[i * 4..(i + 1) * 4]),
                    "f32 ALP mismatch at row {i}"
                );
            } else {
                assert_eq!(pk_f32.rows[i], None);
            }
        }

        let pk_f64 = read_parkay_column(&bytes, 0, 10);
        assert_eq!(pk_f64.rows.len(), n);
        for i in 0..n {
            assert_eq!(
                pk_f64.rows[i].as_deref(),
                Some(&f64_bytes[i * 8..(i + 1) * 8]),
                "f64 ALP mismatch at row {i}"
            );
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Auto selector matrix across Portable, Modern, and Compact profiles"
)]
fn auto_encoding_selector_chooses_optimal_encodings_per_profile() {
    let schema = SchemaBuilder::new("auto_select")
        .add_leaf(LeafSpec::new(
            "ts_i64",
            PhysicalType::Int64,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "price_f64",
            PhysicalType::Double,
            Repetition::Required,
        ))
        .add_leaf(
            LeafSpec::new("url_str", PhysicalType::ByteArray, Repetition::Required)
                .with_logical_type(LogicalType::String),
        )
        .add_leaf(LeafSpec::new(
            "flag_bool",
            PhysicalType::Boolean,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "random_f64",
            PhysicalType::Double,
            Repetition::Required,
        ))
        .build()
        .unwrap();

    let n = 4_096_usize;
    let n_u32 = 4_096_u32;
    let ts_bytes: Vec<u8> = (0..n_u32)
        .flat_map(|i| (1_700_000_000_000_i64 + i64::from(i) * 1000).to_le_bytes())
        .collect();
    let price_bytes: Vec<u8> = (0..n_u32)
        .flat_map(|i| {
            ((f64::from(i) * 7.0 + 1000.0) / 100.0)
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    let urls: Vec<String> = (0..n)
        .map(|i| format!("https://storage.example.org/warehouse/2026/12/20/segment-{i:06}.parquet"))
        .collect();
    let url_refs: Vec<&[u8]> = urls.iter().map(String::as_bytes).collect();
    let (url_vals, url_offs) = pack_byte_array32(&url_refs);

    let mut bool_buf = vec![0_u8; n.div_ceil(8)];
    for i in 0..n {
        // Sparse `false` in long `true` runs (realistic boolean filter/flag column):
        // RLE encodes 4,096 bits into ~14 bytes vs PLAIN+Zstd ~28 bytes (> 40% smaller).
        if i != 1_000 && i != 3_000 {
            bool_buf[i >> 3] |= 1 << (i & 7);
        }
    }
    let bool_bits = BitSlice::new(&bool_buf, 0, n).unwrap();

    // Deterministic high-entropy pseudo-random doubles (incompressible & non-ALP).
    let mut rng_state = 0x1234_5678_9ABC_DEF0_u64;
    let random_bytes: Vec<u8> = (0..n)
        .flat_map(|_| {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            // Construct finite non-decimal f64 with full 52-bit mantissa entropy.
            let bits = (0x3FF0_0000_0000_0000_u64) | (rng_state & 0x000F_FFFF_FFFF_FFFF);
            bits.to_le_bytes()
        })
        .collect();

    let inputs = [
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &ts_bytes,
                value_size: 8,
            },
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &price_bytes,
                value_size: 8,
            },
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::ByteArray32 {
                values: &url_vals,
                offsets: &url_offs,
            },
            n as u32,
        ),
        ColumnInput::required(ValuesInput::Bitmap(bool_bits), n as u32),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &random_bytes,
                value_size: 8,
            },
            n as u32,
        ),
    ];

    let extract_encodings = |bytes: &[u8]| -> Vec<_> {
        let (meta, _) = open_parkay(bytes);
        let mut facts = ChunkFacts::new();
        meta.extract(
            &Request::new(Columns::All, 0..1).with_data_page_encodings(),
            &mut facts,
        )
        .unwrap();
        (0..5)
            .map(|col| {
                facts
                    .location(ChunkSlot {
                        row_group: 0,
                        column: col,
                    })
                    .unwrap()
                    .data_page_encodings()
                    .unwrap()
            })
            .collect()
    };

    // 1. Portable -> PLAIN only.
    let portable_bytes = write_file(
        &schema,
        &WriterOptions::from_profile(CompatibilityProfile::Portable).with_dictionary_enabled(false),
        &[(&inputs, n as u64)],
    )
    .unwrap();
    let portable_encs = extract_encodings(&portable_bytes);
    for enc in &portable_encs {
        assert!(enc.contains(Encoding::Plain));
        assert!(!enc.contains(Encoding::DeltaBinaryPacked));
        assert!(!enc.contains(Encoding::Alp));
    }

    // 2. Modern -> DELTA_BINARY_PACKED (ts), BYTE_STREAM_SPLIT (price), DELTA_BYTE_ARRAY (urls),
    //    RLE (bools under Uncompressed), and NO ALP.
    let modern_bytes = write_file(
        &schema,
        &WriterOptions::from_profile(CompatibilityProfile::Modern)
            .with_dictionary_enabled(false)
            .with_column_options(
                3,
                ColumnWriterOptions::new().with_compression(Compression::Uncompressed),
            ),
        &[(&inputs, n as u64)],
    )
    .unwrap();
    let modern_encs = extract_encodings(&modern_bytes);
    assert!(modern_encs[0].contains(Encoding::DeltaBinaryPacked));
    assert!(modern_encs[1].contains(Encoding::ByteStreamSplit));
    assert!(modern_encs[2].contains(Encoding::DeltaByteArray));
    assert!(modern_encs[3].contains(Encoding::Rle));
    assert!(!modern_encs[1].contains(Encoding::Alp));
    for col in 0..5 {
        let pk = read_parkay_column(&modern_bytes, 0, col);
        assert_matches_arrow_rs(&modern_bytes, 0, col as usize, &pk);
    }

    // 3. Compact -> ALP for `price_f64`, NOT ALP for `random_f64`!
    let compact_bytes = write_file(
        &schema,
        &WriterOptions::from_profile(CompatibilityProfile::Compact)
            .with_compression(Compression::Zstd(ZstdLevel::DEFAULT))
            .with_dictionary_enabled(false),
        &[(&inputs, n as u64)],
    )
    .unwrap();
    let compact_encs = extract_encodings(&compact_bytes);
    assert!(compact_encs[1].contains(Encoding::Alp));
    assert!(!compact_encs[4].contains(Encoding::Alp));
    assert!(
        compact_bytes.len() < modern_bytes.len(),
        "expected Compact (ALP) file ({}) to be smaller than Modern ({})",
        compact_bytes.len(),
        modern_bytes.len()
    );
    let pk_price = read_parkay_column(&compact_bytes, 0, 1);
    for i in 0..n {
        assert_eq!(
            pk_price.rows[i].as_deref(),
            Some(&price_bytes[i * 8..(i + 1) * 8])
        );
    }
    let pk_rand = read_parkay_column(&compact_bytes, 0, 4);
    for i in 0..n {
        assert_eq!(
            pk_rand.rows[i].as_deref(),
            Some(&random_bytes[i * 8..(i + 1) * 8])
        );
    }
}

#[test]
fn alp_page_level_fallback_and_chunk_switch_off_preserves_exact_bits() {
    let schema = SchemaBuilder::new("alp_fallback")
        .add_leaf(LeafSpec::new(
            "shifted",
            PhysicalType::Double,
            Repetition::Required,
        ))
        .build()
        .unwrap();

    // 4 pages of 2,048 rows each:
    // Page 0: clean decimal prices -> `Auto` (Compact) chooses ALP!
    // Pages 1 & 2: full-entropy mantissa doubles -> ALP aborts mid-page (2 consecutive fallbacks
    //              lock the chunk off ALP!).
    // Page 3: decoded directly with fallback encoding (never retries ALP).
    let per_page = 2_048_usize;
    let total = per_page * 4;
    let mut rng_state = 0xCAFE_BABE_DEAD_BEEF_u64;
    let bytes_in: Vec<u8> = (0..total as u32)
        .flat_map(|i| {
            let bits = if (i as usize) < per_page {
                // Non-power-of-two decimal prices (0.01 resolution, pseudo-random order):
                // repeating binary mantissa defeats BSS, while ALP packs cleanly at ~14 bits/val!
                (f64::from((i.wrapping_mul(173).wrapping_add(91)) % 10_000) / 100.0).to_bits()
            } else {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                0x3FF0_0000_0000_0000_u64 | (rng_state & 0x000F_FFFF_FFFF_FFFF)
            };
            bits.to_le_bytes()
        })
        .collect();

    let input = ColumnInput::required(
        ValuesInput::Fixed {
            values: &bytes_in,
            value_size: 8,
        },
        total as u32,
    );
    let options = WriterOptions::from_profile(CompatibilityProfile::Compact)
        .with_dictionary_enabled(false)
        .with_data_page_row_count_limit(per_page as u32);
    let file_bytes = write_file(&schema, &options, &[(&[input], total as u64)]).unwrap();

    let (meta, _) = open_parkay(&file_bytes);
    let mut facts = ChunkFacts::new();
    meta.extract(
        &Request::new(Columns::All, 0..1).with_data_page_encodings(),
        &mut facts,
    )
    .unwrap();
    let encs = facts
        .location(ChunkSlot {
            row_group: 0,
            column: 0,
        })
        .unwrap()
        .data_page_encodings()
        .unwrap();
    assert!(encs.contains(Encoding::Alp), "page 0 should use ALP");
    assert!(
        encs.contains(Encoding::ByteStreamSplit) || encs.contains(Encoding::Plain),
        "pages 1..3 should fall back from ALP"
    );

    let pk = read_parkay_column(&file_bytes, 0, 0);
    assert_eq!(pk.rows.len(), total);
    for i in 0..total {
        assert_eq!(
            pk.rows[i].as_deref(),
            Some(&bytes_in[i * 8..(i + 1) * 8]),
            "bit mismatch at row {i}"
        );
    }
}
