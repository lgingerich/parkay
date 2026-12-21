//! Writes seed corpora for the fuzz targets: real footers from parquet-testing (up to
//! 64 KiB each), small synthetic footers, non-struct Thrift values for the Thrift
//! targets, real page-header slices for `page_header_*` targets, full `.parquet` files
//! for `column_read_*` targets (parquet-testing's, plus small files written here for the
//! types those cover thinly), and compact byte-stream seeds for structure-aware
//! (`*_structured`) targets.
//!
//! Run through `cargo xtask fuzz`, or directly with
//! `cargo run --example fuzz_corpus -- TARGET...`.

#![expect(
    clippy::unwrap_used,
    reason = "a one-shot tool that panics on bad fixtures"
)]

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use bench_support::{corpus, fixtures};
use parkay::Limits;
use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, Opened, Request, open};
use parquet::basic::{Compression, Encoding, GzipLevel, ZstdLevel};
use parquet::data_type::{
    BoolType, ByteArray, ByteArrayType, DataType, DoubleType, FixedLenByteArray,
    FixedLenByteArrayType, FloatType, Int32Type, Int64Type, Int96, Int96Type,
};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

/// Seeds larger than this slow the fuzzer down more than they help.
const MAX_SEED: usize = 64 * 1024;

/// Selector bytes matching `fuzz/fuzz_targets/common/mod.rs::TYPES`.
const STRUCT_SELECTOR: u8 = 0;

/// Small valid non-struct Thrift values `(selector, encoded_bytes)` so Thrift targets
/// start with coverage across lists, sets, maps, binaries, scalars, and UUIDs.
const THRIFT_EXTRA_SEEDS: &[(&str, u8, &[u8])] = &[
    // List of 3 i32s: header (size=3 << 4 | I32=5 = 0x35), varints 0, 2, 300.
    ("list-i32", 1, &[0x35, 0x00, 0x02, 0xAC, 0x02]),
    // List of 2 binaries: header (size=2 << 4 | Binary=8 = 0x28), "hi", "".
    ("list-bin", 1, &[0x28, 0x02, b'h', b'i', 0x00]),
    // Set of 2 i64s: header (size=2 << 4 | I64=6 = 0x26), varints 1, -1.
    ("set-i64", 2, &[0x26, 0x02, 0x01]),
    // Map of 1 binary -> i32: size=1, types=(Binary=8 << 4 | I32=5 = 0x85), "k" -> 42.
    ("map-bin-i32", 3, &[0x01, 0x85, 0x01, b'k', 0x54]),
    // Empty map: size=0.
    ("map-empty", 3, &[0x00]),
    // Binary of 4 bytes.
    ("binary", 4, &[0x04, b't', b'e', b's', b't']),
    // Bool element (true).
    ("bool", 5, &[0x01]),
    // I8, I16, I32, I64, Double, UUID.
    ("i8", 6, &[0x7F]),
    ("i16", 7, &[0xAC, 0x02]),
    ("i32", 8, &[0xFE, 0xFF, 0x03]),
    ("i64", 9, &[0x80, 0x80, 0x80, 0x80, 0x10]),
    ("double", 10, &[0, 0, 0, 0, 0, 0, 0xF0, 0x3F]),
    (
        "uuid",
        11,
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
    ),
    // 6-level nested struct (crosses `INLINE_STACK = 4`).
    (
        "deep-struct",
        0,
        &[0x1C, 0x1C, 0x1C, 0x1C, 0x1C, 0x15, 0x02, 0, 0, 0, 0, 0, 0],
    ),
];

/// Builds a `List<Binary>` with 150 elements (selector 1 = `List`) to cross
/// `BINARIES_GROWTH_COUNT_MIN = 128` and exercise `grow_bins` + `skip_list_tail_growing`.
fn wide_binary_list_seed() -> Vec<u8> {
    let mut seed = Vec::with_capacity(4 + 150 * 2);
    seed.push(1); // selector: List
    seed.push(0xF8); // long size + Binary (8)
    seed.extend_from_slice(&[0x96, 0x01]); // varint(150)
    for i in 0_u8..150 {
        seed.push(0x01);
        seed.push(i);
    }
    seed
}

/// Deterministic byte seeds for structure-aware (`*_structured`) targets so every top-level
/// generator mode starts with clean coverage.
fn structured_seeds() -> Vec<Vec<u8>> {
    (0_u8..16)
        .map(|variant| {
            let mut bytes = Vec::with_capacity(64);
            let mut state = u64::from(variant).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
            bytes.push(variant);
            for _ in 0..63 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                bytes.push((state >> 56) as u8);
            }
            bytes
        })
        .collect()
}

/// Reads all `.parquet` files in `testdata/parquet-testing/{data,bad_data}` up to
/// `max_bytes`, sorted by path for deterministic seed numbering.
fn parquet_testing_files(root: &Path, max_bytes: usize) -> Vec<Vec<u8>> {
    let mut paths = Vec::new();
    for sub in [
        "testdata/parquet-testing/data",
        "testdata/parquet-testing/bad_data",
    ] {
        let dir = root.join(sub);
        for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "parquet") {
                paths.push(path);
            }
        }
    }
    paths.sort();
    let mut files = Vec::new();
    for path in paths {
        if let Ok(bytes) = fs::read(&path)
            && bytes.len() <= max_bytes
        {
            files.push(bytes);
        }
    }
    files
}

/// Extracts real page-header slices (up to 512 bytes starting at each chunk's first page
/// and data page) from `parquet-testing` files.
fn page_header_seeds(root: &Path) -> Vec<Vec<u8>> {
    let limits = Limits::new();
    let mut out = Vec::new();
    for file in parquet_testing_files(root, 256 * 1024) {
        let Ok(Opened::File { metadata, .. }) = open(&file, file.len() as u64, &limits, None)
        else {
            continue;
        };
        let rg_count = metadata.row_group_count().min(2);
        let col_count = metadata.column_count().min(8);
        if rg_count == 0 || col_count == 0 {
            continue;
        }
        let cols: Vec<u32> = (0..col_count).collect();
        let mut facts = ChunkFacts::new();
        let req = Request::new(Columns::Indices(&cols), 0..rg_count).with_location();
        if metadata.extract(&req, &mut facts).is_err() {
            continue;
        }
        for rg in 0..rg_count {
            for col in 0..col_count {
                let Some(loc) = facts.location(ChunkSlot {
                    row_group: rg,
                    column: col,
                }) else {
                    continue;
                };
                for offset in [loc.start(), loc.data_page_offset()] {
                    if let Ok(start) = usize::try_from(offset)
                        && start < file.len()
                    {
                        let end = (start + 512).min(file.len());
                        out.push(file[start..end].to_vec());
                    }
                }
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Rows in each written column seed: several pages of [`SEED_PAGE_ROW_COUNT`] rows, and
/// small enough that a seed stays a few KiB.
const SEED_ROW_COUNT: usize = 300;
/// Rows per data page in a written seed, not a multiple of 8 so pages start inside a byte
/// of the output bitmaps.
const SEED_PAGE_ROW_COUNT: usize = 61;
/// Distinct values a dictionary-encoded seed draws from.
const SEED_DICTIONARY_COUNT: usize = 8;

/// A column type the written seeds cover: one parquet-testing has few or no small files of.
#[derive(Clone, Copy)]
enum SeedType {
    Boolean,
    /// `FLOAT`, the constant 4-byte `BYTE_STREAM_SPLIT` and `ALP` kernels.
    Float,
    /// `DOUBLE`, the 8-byte `ALP` kernel.
    Double,
    /// `INT32`, for `DELTA_BINARY_PACKED`'s 32-bit sums.
    Int32,
    /// `INT64`, the constant 8-byte `BYTE_STREAM_SPLIT` kernel and
    /// `DELTA_BINARY_PACKED`'s 64-bit sums.
    Int64,
    /// Variable-width `BYTE_ARRAY` strings, exercising `DELTA_LENGTH_BYTE_ARRAY` and
    /// `DELTA_BYTE_ARRAY` prefix reconstruction.
    ByteArray,
    /// A `FIXED_LEN_BYTE_ARRAY` of this many bytes, read as stored.
    Fixed(usize),
    Int96,
    /// A decimal of this precision in a `FIXED_LEN_BYTE_ARRAY` of this many bytes.
    DecimalFixed {
        width: usize,
        precision: u8,
    },
    /// A decimal of this precision in a `BYTE_ARRAY`, each value up to this many bytes
    /// (zero bytes reading as `0`).
    DecimalByteArray {
        length_max: usize,
        precision: u8,
    },
}

/// How a written seed encodes its data pages.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SeedEncoding {
    Plain,
    /// Every data page dictionary-encoded.
    Dictionary,
    /// Dictionary pages first, then PLAIN once the dictionary outgrows a tiny limit.
    DictionaryFallback,
    /// `RLE` boolean values.
    Rle,
    /// `BYTE_STREAM_SPLIT` values, for the types that allow them.
    ByteStreamSplit,
    /// `DELTA_BINARY_PACKED` values (`INT32`, `INT64`), in order and of steps that change
    /// size every few dozen values, so the miniblocks take many bit widths.
    DeltaBinaryPacked,
    /// `DELTA_LENGTH_BYTE_ARRAY` values (`BYTE_ARRAY` and `BYTE_ARRAY` decimals).
    DeltaLengthByteArray,
    /// `DELTA_BYTE_ARRAY` prefix-encoded values (`BYTE_ARRAY`, `FIXED_LEN_BYTE_ARRAY`,
    /// and decimals over either).
    DeltaByteArray,
    /// `ALP` floating-point values (`FLOAT`, `DOUBLE`) with decimals and IEEE-754
    /// exceptions.
    Alp,
}

/// One written seed's layout.
#[derive(Clone, Copy)]
struct SeedLayout {
    nullable: bool,
    optional_ancestors: u8,
    version: WriterVersion,
    compression: Compression,
    encoding: SeedEncoding,
}

/// The layouts every seed type is written in: required and nullable, V1 and V2, several
/// codecs, and PLAIN, dictionary, and fallback-to-PLAIN chunks. `BOOLEAN`, which has no
/// dictionary, takes PLAIN in their place and adds an `RLE` chunk. The types that allow
/// `BYTE_STREAM_SPLIT` add a required V1 and a nullable V2 chunk of it, the integers the
/// same of `DELTA_BINARY_PACKED`, and `BOOLEAN` the same of `RLE`.
fn seed_layouts(seed_type: SeedType) -> Vec<SeedLayout> {
    let dictionary = !matches!(seed_type, SeedType::Boolean);
    let rle = matches!(seed_type, SeedType::Boolean);
    let split = matches!(
        seed_type,
        SeedType::Float | SeedType::Int64 | SeedType::Fixed(_) | SeedType::DecimalFixed { .. }
    );
    let delta = matches!(seed_type, SeedType::Int32 | SeedType::Int64);
    let delta_length = matches!(
        seed_type,
        SeedType::ByteArray | SeedType::DecimalByteArray { .. }
    );
    let alp = matches!(seed_type, SeedType::Float | SeedType::Double);
    let delta_byte_array = matches!(
        seed_type,
        SeedType::ByteArray
            | SeedType::Fixed(_)
            | SeedType::DecimalFixed { .. }
            | SeedType::DecimalByteArray { .. }
    );
    let pick = |encoding| {
        if dictionary {
            encoding
        } else {
            SeedEncoding::Plain
        }
    };
    let mut layouts = vec![
        SeedLayout {
            nullable: false,
            optional_ancestors: 0,
            version: WriterVersion::PARQUET_1_0,
            compression: Compression::UNCOMPRESSED,
            encoding: SeedEncoding::Plain,
        },
        SeedLayout {
            nullable: true,
            optional_ancestors: 0,
            version: WriterVersion::PARQUET_2_0,
            compression: Compression::SNAPPY,
            encoding: pick(SeedEncoding::Dictionary),
        },
        SeedLayout {
            nullable: true,
            optional_ancestors: 0,
            version: WriterVersion::PARQUET_1_0,
            compression: Compression::ZSTD(ZstdLevel::default()),
            encoding: pick(SeedEncoding::DictionaryFallback),
        },
        SeedLayout {
            nullable: false,
            optional_ancestors: 0,
            version: WriterVersion::PARQUET_2_0,
            compression: Compression::GZIP(GzipLevel::default()),
            encoding: if dictionary {
                SeedEncoding::Dictionary
            } else {
                SeedEncoding::Rle
            },
        },
    ];
    let mut push_pair = |encoding: SeedEncoding, v2_compression: Compression| {
        layouts.extend([
            SeedLayout {
                nullable: false,
                optional_ancestors: 0,
                version: WriterVersion::PARQUET_1_0,
                compression: Compression::UNCOMPRESSED,
                encoding,
            },
            SeedLayout {
                nullable: true,
                optional_ancestors: 0,
                version: WriterVersion::PARQUET_2_0,
                compression: v2_compression,
                encoding,
            },
        ]);
    };
    if split {
        push_pair(SeedEncoding::ByteStreamSplit, Compression::LZ4_RAW);
    }
    if rle {
        push_pair(SeedEncoding::Rle, Compression::LZ4_RAW);
    }
    if delta {
        push_pair(SeedEncoding::DeltaBinaryPacked, Compression::UNCOMPRESSED);
    }
    if delta_length {
        push_pair(SeedEncoding::DeltaLengthByteArray, Compression::LZ4_RAW);
    }
    if delta_byte_array {
        push_pair(SeedEncoding::DeltaByteArray, Compression::LZ4_RAW);
    }
    if alp {
        push_pair(SeedEncoding::Alp, Compression::ZSTD(ZstdLevel::default()));
    }
    layouts
}

/// The types written as seeds, with the name each seed file starts with.
const SEED_TYPES: [(&str, SeedType); 13] = [
    ("boolean", SeedType::Boolean),
    ("binary", SeedType::ByteArray),
    ("float", SeedType::Float),
    ("double", SeedType::Double),
    ("int32", SeedType::Int32),
    ("int64", SeedType::Int64),
    // 16 bytes has a constant-width kernel; 12 bytes takes the general one.
    ("flba16", SeedType::Fixed(16)),
    ("flba12", SeedType::Fixed(12)),
    ("int96", SeedType::Int96),
    // Read as 16-byte integers.
    (
        "decimal-flba16",
        SeedType::DecimalFixed {
            width: 16,
            precision: 38,
        },
    ),
    // Read as 32-byte integers.
    (
        "decimal-flba20",
        SeedType::DecimalFixed {
            width: 20,
            precision: 45,
        },
    ),
    (
        "decimal-binary38",
        SeedType::DecimalByteArray {
            length_max: 16,
            precision: 38,
        },
    ),
    (
        "decimal-binary60",
        SeedType::DecimalByteArray {
            length_max: 25,
            precision: 60,
        },
    ),
];

/// Optional-struct (`def_max >= 2`, `rep_max == 0`) seeds covering bit widths 2..=5 across
/// V1/V2, codecs, and encodings.
fn optional_struct_seeds() -> Vec<(String, Vec<u8>)> {
    let layout = |nullable, optional_ancestors, version, compression, encoding| SeedLayout {
        nullable,
        optional_ancestors,
        version,
        compression,
        encoding,
    };
    let v1 = WriterVersion::PARQUET_1_0;
    let v2 = WriterVersion::PARQUET_2_0;
    let zstd = Compression::ZSTD(ZstdLevel::default());
    let specs = [
        (
            "nested-int32-d2-plain-v1",
            SeedType::Int32,
            layout(true, 1, v1, Compression::UNCOMPRESSED, SeedEncoding::Plain),
        ),
        (
            "nested-int32-d3-dict-v2",
            SeedType::Int32,
            layout(true, 2, v2, Compression::SNAPPY, SeedEncoding::Dictionary),
        ),
        (
            "nested-int32-d5-delta-v2",
            SeedType::Int32,
            layout(
                true,
                4,
                v2,
                Compression::LZ4_RAW,
                SeedEncoding::DeltaBinaryPacked,
            ),
        ),
        (
            "nested-int32-d16-plain-v2",
            SeedType::Int32,
            layout(true, 15, v2, Compression::SNAPPY, SeedEncoding::Plain),
        ),
        (
            "nested-int64-d2-bss-v2",
            SeedType::Int64,
            layout(true, 1, v2, zstd, SeedEncoding::ByteStreamSplit),
        ),
        (
            "nested-bool-d3-rle-v2",
            SeedType::Boolean,
            layout(true, 2, v2, Compression::SNAPPY, SeedEncoding::Rle),
        ),
        (
            "nested-binary-d3-dict-v2",
            SeedType::ByteArray,
            layout(true, 2, v2, Compression::SNAPPY, SeedEncoding::Dictionary),
        ),
        (
            "nested-binary-d4-dlba-v2",
            SeedType::ByteArray,
            layout(
                true,
                3,
                v2,
                Compression::LZ4_RAW,
                SeedEncoding::DeltaLengthByteArray,
            ),
        ),
        (
            "nested-binary-d2-dba-v2",
            SeedType::ByteArray,
            layout(
                true,
                1,
                v2,
                Compression::SNAPPY,
                SeedEncoding::DeltaByteArray,
            ),
        ),
        (
            "nested-flba12-d3-plain-v1",
            SeedType::Fixed(12),
            layout(false, 3, v1, Compression::SNAPPY, SeedEncoding::Plain),
        ),
    ];
    specs
        .iter()
        .enumerate()
        .map(|(idx, &(name, seed_type, spec_layout))| {
            (
                name.to_owned(),
                write_column_seed(seed_type, spec_layout, 900 + idx as u64),
            )
        })
        .collect()
}

/// Writes the small single-column files for [`SEED_TYPES`] in every [`seed_layouts`]
/// layout, plus optional-struct seeds, named for both.
fn column_seeds() -> Vec<(String, Vec<u8>)> {
    let mut seeds = Vec::new();
    for (name, seed_type) in SEED_TYPES {
        for (index, layout) in seed_layouts(seed_type).into_iter().enumerate() {
            let nullability = if layout.nullable {
                "optional"
            } else {
                "required"
            };
            let version = match layout.version {
                WriterVersion::PARQUET_1_0 => "v1",
                WriterVersion::PARQUET_2_0 => "v2",
            };
            seeds.push((
                format!("column-{name}-{index}-{nullability}-{version}"),
                write_column_seed(seed_type, layout, index as u64),
            ));
        }
    }
    seeds.extend(optional_struct_seeds());
    seeds
}

/// One seed file of [`SEED_ROW_COUNT`] rows of `seed_type`, laid out as `layout`, with
/// values drawn from `seed`.
fn write_column_seed(seed_type: SeedType, layout: SeedLayout, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5DEE_CE66_D1CE_4E5B;
    let mut random = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 11
    };
    let def_max = layout.optional_ancestors + u8::from(layout.nullable);
    let definition_levels: Option<Vec<i16>> = (def_max > 0).then(|| {
        if def_max == 1 {
            (0..SEED_ROW_COUNT)
                .map(|_| i16::from(random() % 4 != 0))
                .collect()
        } else {
            let modulus = u64::from(def_max) + 1;
            let mut levels = Vec::with_capacity(SEED_ROW_COUNT);
            while levels.len() < SEED_ROW_COUNT {
                let r = random();
                let val = if r.is_multiple_of(4) {
                    i16::from(def_max)
                } else {
                    i16::try_from((r >> 4) % modulus).unwrap()
                };
                let run_len = if r & 4 == 0 {
                    1
                } else {
                    usize::try_from((r >> 10) % 16 + 4).unwrap()
                };
                let take = run_len.min(SEED_ROW_COUNT - levels.len());
                levels.extend(std::iter::repeat_n(val, take));
            }
            levels
        }
    });
    let present_level = i16::from(def_max);
    let value_count = definition_levels.as_ref().map_or(SEED_ROW_COUNT, |levels| {
        levels
            .iter()
            .filter(|&&level| level == present_level)
            .count()
    });
    // A dictionary seed repeats a few values; a delta seed takes ascending ones in order;
    // any other draws a new one every row.
    let distinct_count = match layout.encoding {
        SeedEncoding::Dictionary => SEED_DICTIONARY_COUNT,
        SeedEncoding::Plain
        | SeedEncoding::DictionaryFallback
        | SeedEncoding::Rle
        | SeedEncoding::ByteStreamSplit
        | SeedEncoding::DeltaBinaryPacked
        | SeedEncoding::DeltaLengthByteArray
        | SeedEncoding::DeltaByteArray
        | SeedEncoding::Alp => value_count,
    };
    let mut palette: Vec<Vec<u8>> = if layout.encoding == SeedEncoding::DeltaBinaryPacked {
        ascending_values(seed_type, value_count, &mut random)
    } else if layout.encoding == SeedEncoding::Alp {
        alp_values(seed_type, value_count, &mut random)
    } else {
        (0..distinct_count)
            .map(|_| seed_value(seed_type, &mut random))
            .collect()
    };
    if layout.encoding == SeedEncoding::DeltaByteArray {
        palette.sort();
    }
    let values: Vec<&[u8]> = if matches!(
        layout.encoding,
        SeedEncoding::DeltaBinaryPacked | SeedEncoding::DeltaByteArray | SeedEncoding::Alp
    ) {
        palette.iter().map(Vec::as_slice).collect()
    } else {
        (0..value_count)
            .map(|_| {
                let index = random() % palette.len().max(1) as u64;
                palette[usize::try_from(index).unwrap()].as_slice()
            })
            .collect()
    };
    let repetition = if layout.nullable {
        "optional"
    } else {
        "required"
    };
    let levels = definition_levels.as_deref();
    write_typed_seed(
        seed_type,
        repetition,
        layout.optional_ancestors,
        &values,
        levels,
        seed_properties(layout),
    )
}

/// Wraps a leaf declaration in `optional_ancestors` nested `optional group`s.
fn wrap_optional_ancestors(leaf_decl: &str, optional_ancestors: u8) -> String {
    if optional_ancestors == 0 {
        return format!("{leaf_decl};");
    }
    let mut out = String::new();
    for depth in 0..optional_ancestors {
        write!(out, "optional group g{depth} {{ ").unwrap();
    }
    out.push_str(leaf_decl);
    out.push(';');
    for _ in 0..optional_ancestors {
        out.push_str(" }");
    }
    out
}

/// A file of one `seed_type` column with `repetition`, holding `values` (the present ones
/// only when `levels` is given), each as [`seed_value`] made it.
fn write_typed_seed(
    seed_type: SeedType,
    repetition: &str,
    optional_ancestors: u8,
    values: &[&[u8]],
    levels: Option<&[i16]>,
    properties: WriterProperties,
) -> Vec<u8> {
    let decl = |leaf: &str| wrap_optional_ancestors(leaf, optional_ancestors);
    match seed_type {
        SeedType::Boolean => write_seed::<BoolType>(
            &decl(&format!("{repetition} boolean a")),
            &values.iter().map(|v| v[0] & 1 == 1).collect::<Vec<_>>(),
            levels,
            properties,
        ),
        SeedType::Float => write_seed::<FloatType>(
            &decl(&format!("{repetition} float a")),
            &le_values(values, f32::from_le_bytes),
            levels,
            properties,
        ),
        SeedType::Double => write_seed::<DoubleType>(
            &decl(&format!("{repetition} double a")),
            &le_values(values, f64::from_le_bytes),
            levels,
            properties,
        ),
        SeedType::Int32 => write_seed::<Int32Type>(
            &decl(&format!("{repetition} int32 a")),
            &le_values(values, i32::from_le_bytes),
            levels,
            properties,
        ),
        SeedType::Int64 => write_seed::<Int64Type>(
            &decl(&format!("{repetition} int64 a")),
            &le_values(values, i64::from_le_bytes),
            levels,
            properties,
        ),
        SeedType::ByteArray => write_seed::<ByteArrayType>(
            &decl(&format!("{repetition} binary a")),
            &byte_array_values(values),
            levels,
            properties,
        ),
        SeedType::Fixed(width) => write_seed::<FixedLenByteArrayType>(
            &decl(&format!("{repetition} fixed_len_byte_array({width}) a")),
            &fixed_values(values),
            levels,
            properties,
        ),
        SeedType::Int96 => write_seed::<Int96Type>(
            &decl(&format!("{repetition} int96 a")),
            &int96_values(values),
            levels,
            properties,
        ),
        SeedType::DecimalFixed { width, precision } => write_seed::<FixedLenByteArrayType>(
            &decl(&format!(
                "{repetition} fixed_len_byte_array({width}) a (DECIMAL({precision}, 2))"
            )),
            &fixed_values(values),
            levels,
            properties,
        ),
        SeedType::DecimalByteArray { precision, .. } => write_seed::<ByteArrayType>(
            &decl(&format!("{repetition} binary a (DECIMAL({precision}, 2))")),
            &byte_array_values(values),
            levels,
            properties,
        ),
    }
}

fn le_values<const N: usize, T>(values: &[&[u8]], decode: fn([u8; N]) -> T) -> Vec<T> {
    values
        .iter()
        .map(|value| decode(value[..N].try_into().unwrap()))
        .collect()
}

fn int96_values(values: &[&[u8]]) -> Vec<Int96> {
    values
        .iter()
        .map(|value| {
            let word = |index: usize| {
                u32::from_le_bytes(value[index * 4..index * 4 + 4].try_into().unwrap())
            };
            let mut int96 = Int96::new();
            int96.set_data(word(0), word(1), word(2));
            int96
        })
        .collect()
}

/// Writer properties for `layout`: small pages and no statistics.
fn seed_properties(layout: SeedLayout) -> WriterProperties {
    let properties = WriterProperties::builder()
        .set_writer_version(layout.version)
        .set_compression(layout.compression)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_data_page_row_count_limit(SEED_PAGE_ROW_COUNT)
        .set_write_batch_size(SEED_PAGE_ROW_COUNT);
    // Naming `PLAIN` keeps arrow-rs from falling back to a V2 default (`DELTA_*`, `RLE`),
    // which the layouts that want it name themselves.
    let properties = match layout.encoding {
        SeedEncoding::Plain => properties
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::PLAIN),
        SeedEncoding::Dictionary => properties
            .set_dictionary_enabled(true)
            .set_encoding(Encoding::PLAIN),
        SeedEncoding::DictionaryFallback => properties
            .set_dictionary_enabled(true)
            .set_dictionary_page_size_limit(256)
            .set_encoding(Encoding::PLAIN),
        SeedEncoding::Rle => properties
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::RLE),
        SeedEncoding::ByteStreamSplit => properties
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::BYTE_STREAM_SPLIT),
        SeedEncoding::DeltaBinaryPacked => properties
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::DELTA_BINARY_PACKED),
        SeedEncoding::DeltaLengthByteArray => properties
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::DELTA_LENGTH_BYTE_ARRAY),
        SeedEncoding::DeltaByteArray => properties
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::DELTA_BYTE_ARRAY),
        SeedEncoding::Alp => properties
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::ALP),
    };
    properties.build()
}

/// `count` values of `seed_type` (`INT32` or `INT64`) as their stored bytes, each above
/// the last by a step of a bit count that changes every 40 values, wrapping: deltas of
/// every bit width, and some constant runs.
fn ascending_values(
    seed_type: SeedType,
    count: usize,
    random: &mut impl FnMut() -> u64,
) -> Vec<Vec<u8>> {
    let mut last = random();
    let mut step_bits = 0;
    (0..count)
        .map(|index| {
            if index % 40 == 0 {
                step_bits = random() % 65;
            }
            let step = match step_bits {
                0 => 3,
                64 => random(),
                bits => random() >> (64 - bits),
            };
            last = last.wrapping_add(step);
            match seed_type {
                SeedType::Int32 => last.to_le_bytes()[..4].to_vec(),
                _ => last.to_le_bytes().to_vec(),
            }
        })
        .collect()
}

/// `count` decimal-friendly `FLOAT` or `DOUBLE` values with ~5% IEEE-754 exceptions
/// (custom NaN payloads, `-0.0`, `±Inf`, subnormals) so ALP encodes both scaled deltas
/// and exception patches.
fn alp_values(seed_type: SeedType, count: usize, random: &mut impl FnMut() -> u64) -> Vec<Vec<u8>> {
    const F32_SPECIALS: [u32; 6] = [
        0x7FC0_DEAD,
        0xFFC0_0001,
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        (-0.0_f32).to_bits(),
        1e-40_f32.to_bits(),
    ];
    const F64_SPECIALS: [u64; 6] = [
        0x7FF8_00DE_ADBE_EF00,
        0xFFF8_0000_0000_0001,
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        (-0.0_f64).to_bits(),
        5e-324_f64.to_bits(),
    ];
    (0..count)
        .map(|index| {
            let word = random();
            if let SeedType::Float = seed_type {
                let bits = if index % 19 == 0 {
                    F32_SPECIALS[(index / 19) % F32_SPECIALS.len()]
                } else {
                    let cents = i32::try_from(word % 100_000).unwrap() - 50_000;
                    #[expect(clippy::cast_precision_loss, reason = "fuzz seed generator")]
                    ((cents as f32) * 0.01).to_bits()
                };
                bits.to_le_bytes().to_vec()
            } else {
                let bits = if index % 19 == 0 {
                    F64_SPECIALS[(index / 19) % F64_SPECIALS.len()]
                } else {
                    let units = (word % 1_000_000).cast_signed() - 500_000;
                    #[expect(clippy::cast_precision_loss, reason = "fuzz seed generator")]
                    ((units as f64) * 0.0001).to_bits()
                };
                bits.to_le_bytes().to_vec()
            }
        })
        .collect()
}

/// One value of `seed_type` as its stored bytes: an `INT96` as its three little-endian
/// words, and every other type as Parquet stores it.
fn seed_value(seed_type: SeedType, random: &mut impl FnMut() -> u64) -> Vec<u8> {
    let mut bytes =
        |count: usize| -> Vec<u8> { (0..count).map(|_| random().to_le_bytes()[0]).collect() };
    match seed_type {
        SeedType::Boolean => bytes(1),
        SeedType::Float | SeedType::Int32 => bytes(4),
        SeedType::Int64 | SeedType::Double => bytes(8),
        SeedType::ByteArray => {
            let length = bytes(1)[0] as usize % 28;
            bytes(length)
        }
        SeedType::Fixed(width) | SeedType::DecimalFixed { width, .. } => bytes(width),
        SeedType::Int96 => {
            // Mostly times within 55 years of the Unix epoch; one value in eight is
            // random words, which convert with wrapping.
            let mut value = bytes(12);
            if value[0] % 8 != 0 {
                const JULIAN_DAY_OF_UNIX_EPOCH: u32 = 2_440_588;
                const NANOSECONDS_PER_DAY: u64 = 86_400_000_000_000;
                let words = u64::from_le_bytes(value[..8].try_into().unwrap());
                let nanoseconds = words % NANOSECONDS_PER_DAY;
                let day = JULIAN_DAY_OF_UNIX_EPOCH + u32::from(value[8]) * 80;
                value[..8].copy_from_slice(&nanoseconds.to_le_bytes());
                value[8..].copy_from_slice(&day.to_le_bytes());
            }
            value
        }
        SeedType::DecimalByteArray { length_max, .. } => {
            let length = bytes(1)[0] as usize % (length_max + 1);
            bytes(length)
        }
    }
}

fn byte_array_values(values: &[&[u8]]) -> Vec<ByteArray> {
    values
        .iter()
        .map(|value| ByteArray::from(value.to_vec()))
        .collect()
}

fn fixed_values(values: &[&[u8]]) -> Vec<FixedLenByteArray> {
    values
        .iter()
        .map(|value| FixedLenByteArray::from(ByteArray::from(value.to_vec())))
        .collect()
}

/// A file of one column declared as `column` (including any wrapping optional groups and
/// trailing `;`), in one row group, holding `values` (the present ones only when
/// `definition_levels` is given).
fn write_seed<T: DataType>(
    column: &str,
    values: &[T::T],
    definition_levels: Option<&[i16]>,
    properties: WriterProperties,
) -> Vec<u8> {
    let schema = Arc::new(parse_message_type(&format!("message m {{ {column} }}")).unwrap());
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, Arc::new(properties)).unwrap();
    let mut row_group = writer.next_row_group().unwrap();
    let mut column_writer = row_group.next_column().unwrap().unwrap();
    column_writer
        .typed::<T>()
        .write_batch(values, definition_levels, None)
        .unwrap();
    column_writer.close().unwrap();
    row_group.close().unwrap();
    writer.close().unwrap();
    file
}

fn valid_target_name(root: &Path, target: &str) -> bool {
    !target.is_empty()
        && !target.contains(['/', '\\'])
        && target != "."
        && target != ".."
        && root
            .join(format!("fuzz/fuzz_targets/{target}.rs"))
            .is_file()
}

fn main() -> ExitCode {
    let targets: Vec<String> = std::env::args().skip(1).collect();
    if targets.is_empty() {
        eprintln!("usage: fuzz_corpus TARGET...");
        return ExitCode::FAILURE;
    }

    let root_buf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root_buf.as_path();
    for target in &targets {
        if !valid_target_name(root, target) {
            eprintln!("fuzz_corpus: unknown fuzz target `{target}`");
            return ExitCode::FAILURE;
        }
    }

    let mut footer_seeds = fixtures::parquet_testing(&root.join("testdata"));
    for file in [
        corpus::uniform_file(4, 3),
        corpus::uniform_file(3, 20),
        corpus::varied_file(6, 12),
        corpus::alternating_file(4, 6),
    ] {
        footer_seeds.push(fixtures::footer(&file).unwrap().to_vec());
    }
    footer_seeds.retain(|footer| footer.len() <= MAX_SEED);

    for target in &targets {
        let dir = root.join("fuzz/corpus").join(target);
        fs::create_dir_all(&dir).unwrap();
        if target.ends_with("_structured") {
            let synth = structured_seeds();
            for (i, bytes) in synth.iter().enumerate() {
                fs::write(dir.join(format!("synth-{i:02}")), bytes).unwrap();
            }
            println!("{target}: {} seeds in {}", synth.len(), dir.display());
            continue;
        }
        if target.starts_with("page_header_") {
            let headers = page_header_seeds(root);
            for (i, bytes) in headers.iter().enumerate() {
                fs::write(dir.join(format!("page-header-{i:03}")), bytes).unwrap();
            }
            println!("{target}: {} seeds in {}", headers.len(), dir.display());
            continue;
        }
        if target.starts_with("column_read_") {
            let files = parquet_testing_files(root, MAX_SEED);
            for (i, bytes) in files.iter().enumerate() {
                fs::write(dir.join(format!("file-{i:03}")), bytes).unwrap();
            }
            let columns = column_seeds();
            for (name, bytes) in &columns {
                debug_assert!(bytes.len() <= MAX_SEED);
                fs::write(dir.join(name), bytes).unwrap();
            }
            println!(
                "{target}: {} seeds in {}",
                files.len() + columns.len(),
                dir.display()
            );
            continue;
        }
        for (i, footer) in footer_seeds.iter().enumerate() {
            let mut seed = vec![STRUCT_SELECTOR];
            seed.extend_from_slice(footer);
            fs::write(dir.join(format!("footer-{i:03}")), seed).unwrap();
        }
        let mut count = footer_seeds.len();
        if target.starts_with("thrift_") {
            for (name, selector, bytes) in THRIFT_EXTRA_SEEDS {
                let mut seed = vec![*selector];
                seed.extend_from_slice(bytes);
                fs::write(dir.join(format!("thrift-{name}")), seed).unwrap();
                count += 1;
            }
            fs::write(dir.join("thrift-wide-bin-list"), wide_binary_list_seed()).unwrap();
            count += 1;
        }
        println!("{target}: {count} seeds in {}", dir.display());
    }
    ExitCode::SUCCESS
}
