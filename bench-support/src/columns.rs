//! Files for the column-read benchmarks (`benches/column.rs`), written by arrow-rs in
//! memory when a benchmark starts.
//!
//! Each entry is one file with one column, shaped to bring out one cost of reading a
//! column chunk. Entries are added as the reader learns to read more: required and
//! nullable flat fixed-width, optional-struct nested, `BOOLEAN`, `BYTE_ARRAY`, `INT96`,
//! and decimal columns stored PLAIN, dictionary-encoded (`RLE_DICTIONARY`),
//! `BYTE_STREAM_SPLIT`, `RLE` (`BOOLEAN`), `DELTA_BINARY_PACKED`,
//! `DELTA_LENGTH_BYTE_ARRAY`, or `DELTA_BYTE_ARRAY`, V1 and V2 data pages, uncompressed
//! or compressed with Snappy, Zstd, LZ4 raw, gzip, or Brotli, with or without per-page
//! CRC-32 checksums, which is what `parkay::column` reads.

use std::ops::RangeInclusive;
use std::sync::Arc;

use parquet::basic::{BrotliLevel, Compression, Encoding, GzipLevel, ZstdLevel};
use parquet::data_type::{
    BoolType, ByteArray, ByteArrayType, DataType, DoubleType, FixedLenByteArray,
    FixedLenByteArrayType, FloatType, Int32Type, Int64Type, Int96, Int96Type,
};
use parquet::file::metadata::{ParquetMetaDataReader, ParquetMetaDataWriter};
use parquet::file::properties::{
    EnabledStatistics, WriterProperties, WriterPropertiesBuilder, WriterVersion,
};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use parquet::schema::types::SchemaDescriptor;

/// Bytes of decoded values in every entry: enough that a read does not fit in a core's
/// own caches, as a scan of a real column does. A smoke-test build keeps every
/// entry's shape (several pages in each row group, and more rows than the largest
/// dictionary has entries) at 1 MiB, so writing all the entries takes about a second.
const VALUES_SIZE: usize = if crate::SMOKE { 1 << 20 } else { 64 << 20 };

/// Row groups in every entry.
const ROW_GROUP_COUNT: usize = 4;

/// Rows in a page of the writer's default size. arrow-rs ends a page at 20,000 rows or
/// 1 MiB, whichever comes first, and checks after each write batch of 1,024 rows, so a
/// page of 4- or 8-byte values holds 20,480 rows: 80 KiB or 160 KiB.
pub const PAGE_ROW_COUNT_DEFAULT: usize = 20_480;

/// Which codec a fixture's pages are compressed with, used to run the matching
/// decompression floor in `benches/column.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixtureCodec {
    /// Uncompressed pages.
    Uncompressed,
    /// Snappy raw blocks.
    Snappy,
    /// Zstandard frames (level 1, arrow-rs's default).
    Zstd,
    /// LZ4 raw blocks.
    Lz4Raw,
    /// Gzip members (level 6, arrow-rs's default).
    Gzip,
    /// Brotli streams (quality 1, arrow-rs's default).
    Brotli,
}

/// One entry of the corpus: a file holding one column, written when asked for.
#[derive(Debug, Clone, Copy)]
pub struct ColumnFixture {
    /// The entry's name, which names its benchmark group `column_NAME`.
    pub name: &'static str,
    /// Bytes of decoded values in the file: what a read of every chunk writes.
    pub values_size: usize,
    /// The codec the entry's pages are compressed with.
    pub codec: FixtureCodec,
    /// Whether every data page header carries a valid IEEE CRC-32 checksum.
    pub has_crc: bool,
    /// Whether to also benchmark UTF-8 validation (`read_utf8`) on this entry.
    pub bench_utf8: bool,
    /// Whether to also benchmark dictionary-codes mode (`read_codes`) on this entry.
    pub bench_dict_codes: bool,
    write: fn() -> Vec<u8>,
}

impl ColumnFixture {
    /// Writes the entry's file. Listing or filtering benchmarks never calls this, so
    /// only the entries that run are built.
    ///
    /// # Panics
    ///
    /// Panics if arrow-rs fails to write the file, which it does not for these inputs.
    #[must_use]
    pub fn file(&self) -> Vec<u8> {
        (self.write)()
    }
}

fn fixture(
    name: &'static str,
    codec: FixtureCodec,
    has_crc: bool,
    write: fn() -> Vec<u8>,
) -> ColumnFixture {
    ColumnFixture {
        name,
        values_size: VALUES_SIZE,
        codec,
        has_crc,
        bench_utf8: false,
        bench_dict_codes: false,
        write,
    }
}

fn byte_array_fixture(
    name: &'static str,
    values_size: usize,
    codec: FixtureCodec,
    bench_utf8: bool,
    write: fn() -> Vec<u8>,
) -> ColumnFixture {
    ColumnFixture {
        name,
        values_size,
        codec,
        has_crc: false,
        bench_utf8,
        bench_dict_codes: false,
        write,
    }
}

fn dict_fixture(
    name: &'static str,
    codec: FixtureCodec,
    bench_utf8: bool,
    write: fn() -> Vec<u8>,
) -> ColumnFixture {
    ColumnFixture {
        name,
        values_size: VALUES_SIZE,
        codec,
        has_crc: false,
        bench_utf8,
        bench_dict_codes: true,
        write,
    }
}

/// The corpus of the column-read benchmarks.
///
/// - `int32`: 4-byte values in pages of the writer's default size
///   ([`PAGE_ROW_COUNT_DEFAULT`] rows, 80 KiB). The plainest read there is: a copy, with
///   a page header now and then.
/// - `int32_small_pages`: 4-byte values in pages of 1,024 rows, so a page header every
///   4 KiB. Brings out what finding and checking a page costs.
/// - `int32_snappy`: 4-byte values that repeat in short runs, Snappy-compressed, in
///   pages of the default size. What decompression costs, and what a reader adds to it.
/// - `int32_snappy_random`: the values of `int32`, which Snappy cannot shrink and so
///   stores as they are. Decompression is then close to a copy, which is where a copy
///   the reader adds weighs most.
/// - `int32_zstd`: the same repeating values, Zstd-compressed (level 1).
/// - `int32_zstd_random`: the values of `int32`, Zstd-compressed (level 1), bringing out
///   incompressible Zstd raw-block pages and the direct-to-output path.
/// - `int32_lz4_raw`: the same repeating values, LZ4 raw-compressed.
/// - `int32_lz4_raw_random`: the values of `int32`, LZ4 raw-compressed, bringing out the
///   direct-to-output path on incompressible LZ4 blocks.
/// - `int32_gzip`, `int32_gzip_random`, `byte_array_short_gzip`: the repeating values,
///   the values of `int32`, and the pooled strings of `byte_array_short_lz4_raw`,
///   gzip-compressed (level 6).
/// - `int32_brotli`, `int32_brotli_random`, `byte_array_short_brotli`: the same three,
///   Brotli-compressed (quality 1).
/// - `int32_crc`: `int32` with valid per-page CRC-32 checksums stamped into every page
///   header. Measures CRC cost against the memory-copy floor.
/// - `int32_lz4_raw_crc`: `int32_lz4_raw` with valid per-page CRC-32 checksums. Measures
///   CRC cost beside the fastest codec.
/// - `int32_nullable_none`: optional 4-byte values, V1 uncompressed, 0% nulls. Exercises
///   the all-valid fast path (single RLE run, copy + validity fill).
/// - `int32_nullable_sparse`: optional 4-byte values, V1 uncompressed, ~1% nulls.
/// - `int32_nullable_half`: optional 4-byte values, V1 uncompressed, ~50% random nulls.
///   Worst case for bit-packed definition levels and dense-to-row value spreading.
/// - `int32_nullable_dense`: optional 4-byte values, V1 uncompressed, ~90% nulls.
/// - `int64_nullable_half`: optional 8-byte values, V1 uncompressed, ~50% random nulls.
///   The one entry of 8-byte values: a required column of them is a copy, as `int32` is,
///   but spreading values over nulls is built once per width.
/// - `int32_nullable_v2_lz4_raw`: optional 4-byte repeating values, V2 LZ4 raw, ~50%
///   random nulls (uncompressed V2 definition levels + LZ4-compressed dense values).
/// - `byte_array_short`: required variable-length short ASCII strings (4..=16 bytes,
///   mean 10), PLAIN uncompressed. Exercises the lengths-chain walk and UTF-8 validation.
/// - `byte_array_const`: required constant-length 10-byte ASCII strings (ISO-date style),
///   PLAIN uncompressed. Exercises constant-length guess-and-verify.
/// - `byte_array_long`: required longer ASCII strings (64..=256 bytes, mean 160), PLAIN
///   uncompressed. Tests the copy floor and UTF-8 validation on longer strings.
/// - `byte_array_utf8`: required multi-byte UTF-8 strings (8..=24 bytes, mixed 1–4 byte
///   code points), PLAIN uncompressed. Exercises non-ASCII `simdutf8` + boundary check.
/// - `byte_array_nullable_half`: optional variable-length short ASCII strings (4..=16
///   bytes), V1 uncompressed, ~50% random nulls.
/// - `byte_array_short_lz4_raw`: required short ASCII strings drawn from a repeating pool
///   (4..=16 bytes), PLAIN LZ4 raw. Tests compressed byte-array decoding.
/// - `int32_dict_pow2`: required 4-byte dictionary-encoded values with 256 distinct
///   entries (`bit_width == 8`, fills power-of-two width, L1-resident, `u8` codes).
/// - `int32_dict_nonpow2`: required 4-byte dictionary-encoded values with 200 distinct
///   entries (`bit_width == 8`, non-power-of-two -> block-level bounds validation).
/// - `int32_dict_large`: required 4-byte dictionary-encoded values with 65,000 distinct
///   entries (`bit_width == 16`, 260 KiB dictionary exceeding L1D, `u16` codes).
/// - `int32_dict_nullable_half`: optional 4-byte dictionary-encoded values with 256
///   distinct entries, ~50% random nulls.
/// - `byte_array_dict_short`: required short ASCII strings (4..=16 bytes, 200 distinct
///   entries, all `<= 32` bytes), dictionary-encoded uncompressed. Exercises materialized
///   string gather, once-per-dictionary UTF-8 validation, and `u8` dictionary codes.
/// - `byte_array_dict_nullable_half`: optional short ASCII strings (4..=16 bytes, 200
///   distinct entries), dictionary-encoded uncompressed, ~50% random nulls.
#[must_use]
pub fn column_fixtures() -> Vec<ColumnFixture> {
    vec![
        fixture("int32", FixtureCodec::Uncompressed, false, || {
            write::<Int32Type>("required int32 a", &int32_values(), None, properties())
        }),
        fixture(
            "int32_small_pages",
            FixtureCodec::Uncompressed,
            false,
            || {
                let properties = properties()
                    .set_write_batch_size(1024)
                    .set_data_page_row_count_limit(1024);
                write::<Int32Type>("required int32 a", &int32_values(), None, properties)
            },
        ),
        fixture("int32_snappy", FixtureCodec::Snappy, false, || {
            let properties = properties().set_compression(Compression::SNAPPY);
            write::<Int32Type>("required int32 a", &int32_run_values(), None, properties)
        }),
        fixture("int32_snappy_random", FixtureCodec::Snappy, false, || {
            let properties = properties().set_compression(Compression::SNAPPY);
            write::<Int32Type>("required int32 a", &int32_values(), None, properties)
        }),
        fixture("int32_zstd", FixtureCodec::Zstd, false, || {
            let properties = properties().set_compression(Compression::ZSTD(ZstdLevel::default()));
            write::<Int32Type>("required int32 a", &int32_run_values(), None, properties)
        }),
        fixture("int32_zstd_random", FixtureCodec::Zstd, false, || {
            let properties = properties().set_compression(Compression::ZSTD(ZstdLevel::default()));
            write::<Int32Type>("required int32 a", &int32_values(), None, properties)
        }),
        fixture("int32_lz4_raw", FixtureCodec::Lz4Raw, false, || {
            let properties = properties().set_compression(Compression::LZ4_RAW);
            write::<Int32Type>("required int32 a", &int32_run_values(), None, properties)
        }),
        fixture("int32_lz4_raw_random", FixtureCodec::Lz4Raw, false, || {
            let properties = properties().set_compression(Compression::LZ4_RAW);
            write::<Int32Type>("required int32 a", &int32_values(), None, properties)
        }),
    ]
    .into_iter()
    .chain(gzip_brotli_column_fixtures())
    .chain(crc_column_fixtures())
    .chain(nullable_column_fixtures())
    .chain(nested_struct_column_fixtures())
    .chain(byte_array_column_fixtures())
    .chain(dictionary_column_fixtures())
    .chain(fixed_len_byte_array_column_fixtures())
    .chain(boolean_column_fixtures())
    .chain(conversion_column_fixtures())
    .chain(byte_stream_split_column_fixtures())
    .chain(delta_binary_packed_column_fixtures())
    .chain(alp_column_fixtures())
    .chain(delta_length_byte_array_column_fixtures())
    .chain(delta_byte_array_column_fixtures())
    .chain(repeated_column_fixtures())
    .collect()
}

/// Optional-struct nested entries (`definition_level_max` 2 and 3, no repetition), PLAIN
/// uncompressed, each [`VALUES_SIZE`] bytes of `INT32` rows:
/// - `int32_struct_d2_mixed`: `optional group s { optional int32 a; }` (`def_max == 2`),
///   ~50% valid (`2`), ~25% leaf-null (`1`), ~25% struct-null (`0`). Worst case for
///   2-bit bit-packed definition levels, leaf spreading, and 1-ancestor extraction.
/// - `int32_struct_d2_mostly_valid`: the same schema, ~99% valid (`2`), ~1% nulls split
///   across `0` and `1` (long repeated runs of `2` interspersed with rare nulls).
/// - `int32_struct_d3_mixed`: `optional group outer { optional group inner { optional
///   int32 a; } }` (`def_max == 3`), ~50% valid (`3`), ~50% nulls split evenly across
///   `0`, `1`, and `2`. Exercises 0, 1, and 2 ancestor validity bitmaps in one pass.
/// - `int32_struct_d3_mostly_valid`: the same schema, ~99% valid (`3`), ~1% nulls split
///   across `0`, `1`, and `2`.
fn nested_struct_column_fixtures() -> [ColumnFixture; 4] {
    const D2_SCHEMA: &str = "message m { optional group s { optional int32 a; } }";
    const D3_SCHEMA: &str =
        "message m { optional group outer { optional group inner { optional int32 a; } } }";
    [
        fixture(
            "int32_struct_d2_mixed",
            FixtureCodec::Uncompressed,
            false,
            || {
                let def = nested_def_levels(VALUES_SIZE / 4, 2, 50);
                write_with_schema::<Int32Type>(D2_SCHEMA, &int32_values(), Some(&def), properties())
            },
        ),
        fixture(
            "int32_struct_d2_mostly_valid",
            FixtureCodec::Uncompressed,
            false,
            || {
                let def = nested_def_levels(VALUES_SIZE / 4, 2, 1);
                write_with_schema::<Int32Type>(D2_SCHEMA, &int32_values(), Some(&def), properties())
            },
        ),
        fixture(
            "int32_struct_d3_mixed",
            FixtureCodec::Uncompressed,
            false,
            || {
                let def = nested_def_levels(VALUES_SIZE / 4, 3, 50);
                write_with_schema::<Int32Type>(D3_SCHEMA, &int32_values(), Some(&def), properties())
            },
        ),
        fixture(
            "int32_struct_d3_mostly_valid",
            FixtureCodec::Uncompressed,
            false,
            || {
                let def = nested_def_levels(VALUES_SIZE / 4, 3, 1);
                write_with_schema::<Int32Type>(D3_SCHEMA, &int32_values(), Some(&def), properties())
            },
        ),
    ]
}

/// Repeatable multi-level definition levels in `0..=max_def`: approximately
/// `100 - null_percent` percent of rows are valid (`max_def`), and the remaining
/// `null_percent` percent are spread evenly across `0..max_def`.
fn nested_def_levels(count: usize, max_def: i16, null_percent: u8) -> Vec<i16> {
    let threshold = (u32::from(null_percent) * 65_536) / 100;
    let null_levels = u64::try_from(max_def).unwrap_or(1);
    lcg_sequence(count, 0xD1B5_4A32_D192_ED03_u64)
        .map(|word| {
            if u32::from((word & 0xFFFF) as u16) >= threshold {
                max_def
            } else {
                i16::try_from((word >> 16) % null_levels).unwrap_or(0)
            }
        })
        .collect()
}

/// `DELTA_LENGTH_BYTE_ARRAY` entries, uncompressed, matching the PLAIN `BYTE_ARRAY` and
/// `decimal_byte_array` entries so the two encodings compare on identical data:
/// - `byte_array_delta_length_short`: required short ASCII strings (4..=16 bytes, mean 10).
/// - `byte_array_delta_length_long`: required longer ASCII strings (64..=256 bytes, mean 160).
/// - `byte_array_delta_length_utf8`: required multi-byte UTF-8 strings (8..=24 bytes).
/// - `byte_array_delta_length_nullable_half`: optional short ASCII strings, ~50% random nulls.
/// - `decimal_byte_array_delta_length`: required `DECIMAL(38, 2)` in `BYTE_ARRAY`, 1..=16 bytes.
fn delta_length_byte_array_column_fixtures() -> [ColumnFixture; 5] {
    const ENCODING: Encoding = Encoding::DELTA_LENGTH_BYTE_ARRAY;
    [
        byte_array_fixture(
            "byte_array_delta_length_short",
            VALUES_SIZE,
            FixtureCodec::Uncompressed,
            true,
            || {
                let values = ascii_byte_arrays(4, 16, VALUES_SIZE);
                write_byte_arrays("required binary a (UTF8)", &values, None, ENCODING)
            },
        ),
        byte_array_fixture(
            "byte_array_delta_length_long",
            VALUES_SIZE,
            FixtureCodec::Uncompressed,
            true,
            || {
                let values = ascii_byte_arrays(64, 256, VALUES_SIZE);
                write_byte_arrays("required binary a (UTF8)", &values, None, ENCODING)
            },
        ),
        byte_array_fixture(
            "byte_array_delta_length_utf8",
            VALUES_SIZE,
            FixtureCodec::Uncompressed,
            true,
            || {
                let values = multibyte_utf8_byte_arrays(VALUES_SIZE);
                write_byte_arrays("required binary a (UTF8)", &values, None, ENCODING)
            },
        ),
        byte_array_fixture(
            "byte_array_delta_length_nullable_half",
            VALUES_SIZE,
            FixtureCodec::Uncompressed,
            false,
            || {
                let values = ascii_byte_arrays(4, 16, VALUES_SIZE);
                let def = null_mask_with_valid_count(values.len(), 50);
                write_byte_arrays("optional binary a (UTF8)", &values, Some(&def), ENCODING)
            },
        ),
        conversion_fixture("decimal_byte_array_delta_length", 16, false, || {
            write_decimal_byte_array(ENCODING)
        }),
    ]
}

/// A file of `BYTE_ARRAY` values declared `column` in `encoding`, required or with
/// `def_levels`.
fn write_byte_arrays(
    column: &str,
    values: &[ByteArray],
    def_levels: Option<&[i16]>,
    encoding: Encoding,
) -> Vec<u8> {
    write::<ByteArrayType>(
        column,
        values,
        def_levels,
        properties().set_encoding(encoding),
    )
}

/// `DELTA_BYTE_ARRAY` (prefix-encoded) entries, uncompressed, with realistic shared
/// prefixes across consecutive rows:
/// - `byte_array_delta_prefix_short`: required short ASCII strings (8..=24 bytes, 5..=14B
///   shared prefix).
/// - `byte_array_delta_prefix_long`: required longer path/URL-shaped ASCII strings
///   (64..=256 bytes, 48..=180B shared prefix).
/// - `byte_array_delta_prefix_nullable_half`: optional short prefix-sharing ASCII strings,
///   ~50% random nulls.
/// - `flba16_delta_prefix`: required 16-byte `FIXED_LEN_BYTE_ARRAY` values with shared
///   leading prefixes (UUIDv7/timestamp-prefixed keys, 8..=12B shared prefix).
/// - `flba16_delta_prefix_nullable_half`: the same, optional, ~50% random nulls: the
///   fixed-width values decoded among nulls.
fn delta_byte_array_column_fixtures() -> [ColumnFixture; 5] {
    const ENCODING: Encoding = Encoding::DELTA_BYTE_ARRAY;
    [
        byte_array_fixture(
            "byte_array_delta_prefix_short",
            VALUES_SIZE,
            FixtureCodec::Uncompressed,
            true,
            || {
                let values = prefix_ascii_byte_arrays(8..=24, 5..=14, VALUES_SIZE);
                write_byte_arrays("required binary a (UTF8)", &values, None, ENCODING)
            },
        ),
        byte_array_fixture(
            "byte_array_delta_prefix_long",
            VALUES_SIZE,
            FixtureCodec::Uncompressed,
            true,
            || {
                let values = prefix_ascii_byte_arrays(64..=256, 48..=180, VALUES_SIZE);
                write_byte_arrays("required binary a (UTF8)", &values, None, ENCODING)
            },
        ),
        byte_array_fixture(
            "byte_array_delta_prefix_nullable_half",
            VALUES_SIZE,
            FixtureCodec::Uncompressed,
            false,
            || {
                let values = prefix_ascii_byte_arrays(8..=24, 5..=14, VALUES_SIZE);
                let def = null_mask_with_valid_count(values.len(), 50);
                write_byte_arrays("optional binary a (UTF8)", &values, Some(&def), ENCODING)
            },
        ),
        flba_fixture("flba16_delta_prefix", 16, false, || {
            write_flba16_delta_prefix(None)
        }),
        flba_fixture("flba16_delta_prefix_nullable_half", 16, false, || {
            write_flba16_delta_prefix(Some(50))
        }),
    ]
}

/// Repeatable printable ASCII byte arrays of lengths in `sizes` where consecutive rows
/// share a prefix of a length in `prefix_sizes` (resetting every 64 rows), totaling
/// exactly `total_bytes` of decoded string data.
fn prefix_ascii_byte_arrays(
    sizes: RangeInclusive<usize>,
    prefix_sizes: RangeInclusive<usize>,
    total_bytes: usize,
) -> Vec<ByteArray> {
    const ALPHABET: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_";
    let size_span = (sizes.end() - sizes.start() + 1) as u64;
    let prefix_span = (prefix_sizes.end() - prefix_sizes.start() + 1) as u64;
    let mean = usize::midpoint(*sizes.start(), *sizes.end()).max(1);
    let mut backing = vec![0_u8; total_bytes];
    let mut ranges = Vec::with_capacity(total_bytes / mean + 1);
    let mut state = 0x3C6E_F372_FE94_F82B_u64;
    let mut position = 0_usize;
    let mut previous_start = 0_usize;
    let mut previous_size = 0_usize;
    let mut row = 0_usize;
    while position < total_bytes {
        let wanted = sizes.start() + usize::try_from(next_lcg(&mut state) % size_span).unwrap_or(0);
        let size = wanted.min(total_bytes - position);
        let prefix_size = if previous_size == 0 || row.is_multiple_of(64) {
            0
        } else {
            let target = prefix_sizes.start()
                + usize::try_from(next_lcg(&mut state) % prefix_span).unwrap_or(0);
            target.min(previous_size).min(size)
        };
        if prefix_size > 0 {
            backing.copy_within(previous_start..previous_start + prefix_size, position);
        }
        let mut cursor = position + prefix_size;
        let end = position + size;
        while cursor < end {
            let mut word = next_lcg(&mut state);
            let step = (end - cursor).min(8);
            for slot in &mut backing[cursor..cursor + step] {
                *slot = ALPHABET[usize::from((word & 63) as u8)];
                word >>= 6;
            }
            cursor += step;
        }
        ranges.push((position, size));
        previous_start = position;
        previous_size = size;
        position = end;
        row += 1;
    }
    let backing = ByteArray::from(backing);
    ranges
        .into_iter()
        .map(|(start, size)| backing.slice(start, size))
        .collect()
}

/// A `DELTA_BYTE_ARRAY` file of 16-byte `FIXED_LEN_BYTE_ARRAY` values with shared leading
/// prefixes (8..=12 bytes between consecutive rows, shaped like timestamp-prefixed keys),
/// as many rows as fit in [`VALUES_SIZE`], required or with `null_percent` nulls.
fn write_flba16_delta_prefix(null_percent: Option<u8>) -> Vec<u8> {
    let count = VALUES_SIZE / 16;
    let mut backing = vec![0_u8; count * 16];
    let mut state = 0xBB67_AE85_84CA_A73B_u64;
    for (index, slot) in backing.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let high = (0x0190_0000_0000_0000_u64).wrapping_add((index / 64) as u64);
        let middle = u32::try_from((index / 4) & 0xFFFF_FFFF).unwrap_or(0);
        let low = (next_lcg(&mut state) & 0xFFFF_FFFF) as u32;
        slot[0..8].copy_from_slice(&high.to_be_bytes());
        slot[8..12].copy_from_slice(&middle.to_be_bytes());
        slot[12..16].copy_from_slice(&low.to_be_bytes());
    }
    let backing = ByteArray::from(backing);
    let values: Vec<FixedLenByteArray> = (0..count)
        .map(|index| FixedLenByteArray::from(backing.slice(index * 16, 16)))
        .collect();
    let (repetition, def) = match null_percent {
        Some(null_percent) => ("optional", Some(null_mask(count, null_percent))),
        None => ("required", None),
    };
    write::<FixedLenByteArrayType>(
        &format!("{repetition} fixed_len_byte_array(16) a"),
        &values,
        def.as_deref(),
        properties().set_encoding(Encoding::DELTA_BYTE_ARRAY),
    )
}

/// `DELTA_BINARY_PACKED` entries, uncompressed, each as many rows as fit in
/// [`VALUES_SIZE`], in blocks of 128 values in 4 miniblocks as arrow-rs writes them. A
/// PLAIN page of the same width is a copy, so `int32` (and every entry's `memcpy`) is the
/// floor these are held to:
/// - `int32_delta_sorted`, `int64_delta_sorted`: ascending ids and microsecond
///   timestamps, each 1 to 16 (ids) or up to 1,024 (timestamps) above the last: narrow
///   miniblocks of 4 to 10 bits.
/// - `int32_delta`, `int64_delta`: the values of `int32`, which do not repeat or sort:
///   miniblocks of 32 and 64 bits, whose unpacking is a widening copy.
/// - `int32_delta_step`, `int64_delta_step`: values a constant step apart, miniblocks of
///   bit width 0: the prefix sum alone.
/// - `int64_delta_nullable_half`: the timestamps of `int64_delta_sorted`, optional, ~50%
///   random nulls: blocks of dense values decoded onto the stack and spread, beside
///   `int64_nullable_half`.
fn delta_binary_packed_column_fixtures() -> [ColumnFixture; 7] {
    [
        fixture(
            "int32_delta_sorted",
            FixtureCodec::Uncompressed,
            false,
            || write_delta::<Int32Type>("int32", &int32_sorted_values(), None),
        ),
        fixture("int32_delta", FixtureCodec::Uncompressed, false, || {
            write_delta::<Int32Type>("int32", &int32_values(), None)
        }),
        fixture(
            "int32_delta_step",
            FixtureCodec::Uncompressed,
            false,
            || {
                let values: Vec<i32> = (0..VALUES_SIZE / 4)
                    .map(|index| i32::try_from(index).unwrap_or(i32::MAX).wrapping_mul(7))
                    .collect();
                write_delta::<Int32Type>("int32", &values, None)
            },
        ),
        fixture(
            "int64_delta_sorted",
            FixtureCodec::Uncompressed,
            false,
            || write_delta::<Int64Type>("int64", &int64_timestamp_values(), None),
        ),
        fixture("int64_delta", FixtureCodec::Uncompressed, false, || {
            write_delta::<Int64Type>("int64", &int64_values(), None)
        }),
        fixture(
            "int64_delta_step",
            FixtureCodec::Uncompressed,
            false,
            || {
                let values: Vec<i64> = (0..VALUES_SIZE / 8)
                    .map(|index| 1_700_000_000_000_000 + 1_000 * i64::try_from(index).unwrap_or(0))
                    .collect();
                write_delta::<Int64Type>("int64", &values, None)
            },
        ),
        fixture(
            "int64_delta_nullable_half",
            FixtureCodec::Uncompressed,
            false,
            || {
                let def = null_mask(VALUES_SIZE / 8, 50);
                write_delta::<Int64Type>("int64", &int64_timestamp_values(), Some(&def))
            },
        ),
    ]
}

/// A `DELTA_BINARY_PACKED` file of `values`, declared `type_name`, required or with
/// `def_levels`.
fn write_delta<T: DataType>(
    type_name: &str,
    values: &[T::T],
    def_levels: Option<&[i16]>,
) -> Vec<u8> {
    let repetition = if def_levels.is_some() {
        "optional"
    } else {
        "required"
    };
    let properties = properties().set_encoding(Encoding::DELTA_BINARY_PACKED);
    write::<T>(
        &format!("{repetition} {type_name} a"),
        values,
        def_levels,
        properties,
    )
}

/// Ascending ids, each 1 to 16 above the last.
fn int32_sorted_values() -> Vec<i32> {
    lcg_sequence(VALUES_SIZE / 4, 0x2545_F491_4F6C_DD1D)
        .scan(0_i32, |last, word| {
            *last = last.wrapping_add(i32::from(u8::try_from(word % 16).unwrap_or(0)) + 1);
            Some(*last)
        })
        .collect()
}

/// Ascending microsecond timestamps, each up to 1,024 above the last.
fn int64_timestamp_values() -> Vec<i64> {
    lcg_sequence(VALUES_SIZE / 8, 0x2545_F491_4F6C_DD1D)
        .scan(1_700_000_000_000_000_i64, |last, word| {
            *last += i64::from(u16::try_from(word % 1_025).unwrap_or(0));
            Some(*last)
        })
        .collect()
}

/// `BYTE_STREAM_SPLIT` entries, uncompressed, of values that do not repeat, each as many
/// rows as fit in [`VALUES_SIZE`]. A PLAIN page of the same width is a copy, so `int32`
/// and `flba16` (and every entry's `memcpy`) are the floor these are held to:
/// - `float_split`, `double_split`: required `FLOAT` and `DOUBLE`, the constant-width
///   kernels of 4 and 8 bytes.
/// - `float_split_nullable_half`: optional `FLOAT`, ~50% random nulls: blocks of dense
///   values decoded onto the stack and spread, beside `int32_nullable_half`.
/// - `flba16_split`, `flba2_split`: required `FIXED_LEN_BYTE_ARRAY(16)` (UUIDs) and
///   `(2)` (float16), the constant-width kernels of 16 (two stages) and 2 bytes.
fn byte_stream_split_column_fixtures() -> [ColumnFixture; 5] {
    [
        flba_fixture("float_split", 4, false, || {
            write_split::<FloatType>("float", &float_values(), None)
        }),
        flba_fixture("double_split", 8, false, || {
            write_split::<DoubleType>("double", &double_values(), None)
        }),
        flba_fixture("float_split_nullable_half", 4, false, || {
            let def = null_mask(VALUES_SIZE / 4, 50);
            write_split::<FloatType>("float", &float_values(), Some(&def))
        }),
        flba_fixture("flba16_split", 16, false, || write_flba_split(16)),
        flba_fixture("flba2_split", 2, false, || write_flba_split(2)),
    ]
}

/// A `BYTE_STREAM_SPLIT` file of `values`, declared `type_name`, required or with
/// `def_levels`.
fn write_split<T: DataType>(
    type_name: &str,
    values: &[T::T],
    def_levels: Option<&[i16]>,
) -> Vec<u8> {
    let repetition = if def_levels.is_some() {
        "optional"
    } else {
        "required"
    };
    let properties = properties().set_encoding(Encoding::BYTE_STREAM_SPLIT);
    write::<T>(
        &format!("{repetition} {type_name} a"),
        values,
        def_levels,
        properties,
    )
}

/// A required `BYTE_STREAM_SPLIT` file of `width`-byte rows that do not repeat, as many
/// as fit in [`VALUES_SIZE`].
fn write_flba_split(width: usize) -> Vec<u8> {
    let count = VALUES_SIZE / width;
    let bytes: Vec<u8> = sequence(count * width / 8 + 1).flatten().collect();
    let values: Vec<FixedLenByteArray> = bytes
        .chunks_exact(width)
        .take(count)
        .map(|value| FixedLenByteArray::from(ByteArray::from(value.to_vec())))
        .collect();
    write_split::<FixedLenByteArrayType>(&format!("fixed_len_byte_array({width})"), &values, None)
}

fn float_values() -> Vec<f32> {
    int32_values()
        .into_iter()
        .map(|value| f32::from_bits(value.cast_unsigned()))
        .collect()
}

fn double_values() -> Vec<f64> {
    int64_values()
        .into_iter()
        .map(|value| f64::from_bits(value.cast_unsigned()))
        .collect()
}

/// Entries whose output form differs from how they are stored, PLAIN uncompressed unless
/// named `_dict`, each [`VALUES_SIZE`] bytes of output:
/// - `int96`: required `INT96` timestamps (12 bytes stored), read as 8-byte nanoseconds.
/// - `int96_nullable_half`: the same, optional, ~50% random nulls.
/// - `decimal16`: required `DECIMAL(38, 2)` in `FIXED_LEN_BYTE_ARRAY(16)`, read as 16-byte
///   little-endian integers: a byte reversal a row.
/// - `decimal16_nullable_half`, `decimal16_dict`: the same with ~50% random nulls, and
///   from 256 dictionary entries.
/// - `decimal5`, `decimal5_nullable_half`, `decimal5_dict`: `DECIMAL(11, 2)` in
///   `FIXED_LEN_BYTE_ARRAY(5)`, the narrow width a writer picks for 11 digits: a sign
///   extension too.
/// - `decimal_byte_array`: required `DECIMAL(38, 2)` in `BYTE_ARRAY`, 1 to 16 bytes a
///   value: a length-prefix walk before the conversion.
fn conversion_column_fixtures() -> [ColumnFixture; 9] {
    [
        conversion_fixture("int96", 8, false, || write_int96(None)),
        conversion_fixture("int96_nullable_half", 8, false, || write_int96(Some(50))),
        conversion_fixture("decimal16", 16, false, || write_decimal(16, None)),
        conversion_fixture("decimal16_nullable_half", 16, false, || {
            write_decimal(16, Some(50))
        }),
        conversion_fixture("decimal16_dict", 16, true, || write_decimal_dict(16)),
        conversion_fixture("decimal5", 16, false, || write_decimal(5, None)),
        conversion_fixture("decimal5_nullable_half", 16, false, || {
            write_decimal(5, Some(50))
        }),
        conversion_fixture("decimal5_dict", 16, true, || write_decimal_dict(5)),
        conversion_fixture("decimal_byte_array", 16, false, || {
            write_decimal_byte_array(Encoding::PLAIN)
        }),
    ]
}

/// An uncompressed entry whose rows take `output_size` bytes once read, as many as fit in
/// [`VALUES_SIZE`].
fn conversion_fixture(
    name: &'static str,
    output_size: usize,
    bench_dict_codes: bool,
    write: fn() -> Vec<u8>,
) -> ColumnFixture {
    ColumnFixture {
        name,
        values_size: VALUES_SIZE / output_size * output_size,
        codec: FixtureCodec::Uncompressed,
        has_crc: false,
        bench_utf8: false,
        bench_dict_codes,
        write,
    }
}

/// A PLAIN file of `INT96` timestamps within about 55 years of the Unix epoch, as many as
/// read into [`VALUES_SIZE`] bytes of nanoseconds, required or with `null_percent` nulls.
fn write_int96(null_percent: Option<u8>) -> Vec<u8> {
    const JULIAN_DAY_OF_UNIX_EPOCH: u32 = 2_440_588;
    const NANOSECONDS_PER_DAY: u64 = 86_400_000_000_000;
    let count = VALUES_SIZE / 8;
    let values: Vec<Int96> = lcg_sequence(count, 0x2F1B_6C3A_9D45_E871)
        .map(|random| {
            let nanoseconds = random % NANOSECONDS_PER_DAY;
            let day = JULIAN_DAY_OF_UNIX_EPOCH + u32::from((random >> 48) as u16 % 20_000);
            let mut value = Int96::new();
            value.set_data(
                (nanoseconds & 0xFFFF_FFFF) as u32,
                (nanoseconds >> 32) as u32,
                day,
            );
            value
        })
        .collect();
    let (repetition, def) = match null_percent {
        Some(null_percent) => ("optional", Some(null_mask(count, null_percent))),
        None => ("required", None),
    };
    write::<Int96Type>(
        &format!("{repetition} int96 a"),
        &values,
        def.as_deref(),
        properties(),
    )
}

/// The declaration of a decimal column stored in `FIXED_LEN_BYTE_ARRAY(width)`, with the
/// most digits that width holds (38 in 16 bytes, 11 in 5).
fn decimal_column(repetition: &str, width: usize) -> String {
    let precision = match width {
        16 => 38,
        _ => 11,
    };
    format!("{repetition} fixed_len_byte_array({width}) a (DECIMAL({precision}, 2))")
}

/// A PLAIN file of `width`-byte decimals that do not repeat, as many as read into
/// [`VALUES_SIZE`] bytes of 16-byte integers, required or with `null_percent` nulls.
fn write_decimal(width: usize, null_percent: Option<u8>) -> Vec<u8> {
    let count = VALUES_SIZE / 16;
    let bytes: Vec<u8> = sequence(count * width / 8 + 1).flatten().collect();
    let values: Vec<FixedLenByteArray> = bytes
        .chunks_exact(width)
        .take(count)
        .map(|value| FixedLenByteArray::from(ByteArray::from(value.to_vec())))
        .collect();
    let (repetition, def) = match null_percent {
        Some(null_percent) => ("optional", Some(null_mask(count, null_percent))),
        None => ("required", None),
    };
    write::<FixedLenByteArrayType>(
        &decimal_column(repetition, width),
        &values,
        def.as_deref(),
        properties(),
    )
}

/// A required dictionary-encoded file of `width`-byte decimals from 256 entries, as many as
/// read into [`VALUES_SIZE`] bytes of 16-byte integers.
fn write_decimal_dict(width: usize) -> Vec<u8> {
    let count = VALUES_SIZE / 16;
    let palette_bytes: Vec<u8> = sequence(256 * width / 8 + 1).flatten().collect();
    let palette: Vec<FixedLenByteArray> = palette_bytes
        .chunks_exact(width)
        .take(256)
        .map(|value| FixedLenByteArray::from(ByteArray::from(value.to_vec())))
        .collect();
    let values: Vec<FixedLenByteArray> = dict_indices(count, 256)
        .map(|index| palette[index].clone())
        .collect();
    write::<FixedLenByteArrayType>(
        &decimal_column("required", width),
        &values,
        None,
        dict_properties(),
    )
}

/// A file of `DECIMAL(38, 2)` values in `BYTE_ARRAY` in `encoding`, 1 to 16 bytes each,
/// as many as read into [`VALUES_SIZE`] bytes of 16-byte integers.
fn write_decimal_byte_array(encoding: Encoding) -> Vec<u8> {
    let count = VALUES_SIZE / 16;
    let backing: Vec<u8> = sequence(count * 2).flatten().collect();
    let backing = ByteArray::from(backing);
    let values: Vec<ByteArray> = lcg_sequence(count, 0x6A09_E667_F3BC_C908)
        .enumerate()
        .map(|(index, random)| backing.slice(index * 16, usize::from((random % 16) as u8) + 1))
        .collect();
    write::<ByteArrayType>(
        "required binary a (DECIMAL(38, 2))",
        &values,
        None,
        properties().set_encoding(encoding),
    )
}

/// Rows in a `BOOLEAN` entry: a bit each, so [`VALUES_SIZE`] rows are an eighth of its
/// bytes of values. Fewer bytes than the other entries, but as many rows as the densest
/// of them has, and still more than a core's own caches hold.
const BOOL_ROW_COUNT: usize = VALUES_SIZE;

/// `BOOLEAN` entries, PLAIN uncompressed, in pages of 20,020 rows (20 write batches of
/// 1,001): not a multiple of 8, so pages start inside a byte of most batches.
/// - `bool`: required random values. A shifted bit copy.
/// - `bool_nullable_half`: optional, ~50% random nulls. The bit-level deposit at its
///   worst for a per-row loop.
/// - `bool_nullable_sparse`: optional, ~1% nulls. Most 56-row windows have a null, so
///   a deposit cannot fall back on copying whole words.
///
/// And `RLE` in version 2 pages, as arrow-rs writes booleans by default, of the same
/// page size:
/// - `bool_rle`: required random values, so every run is bit-packed. The hybrid decoder's
///   copy of bit-packed runs into the bitmap, against `bool`'s copy of PLAIN bits.
/// - `bool_rle_runs`: required runs of 1 to 256 of one value, so most of the values are
///   in repeated runs. The decoder's fills.
/// - `bool_rle_nullable_half`: optional random values, ~50% random nulls. A block of
///   dense bits decoded onto the stack and deposited, against `bool_nullable_half`.
fn boolean_column_fixtures() -> [ColumnFixture; 6] {
    [
        bool_fixture("bool", || write_bool(None)),
        bool_fixture("bool_nullable_half", || write_bool(Some(50))),
        bool_fixture("bool_nullable_sparse", || write_bool(Some(1))),
        bool_fixture("bool_rle", || write_bool_rle(&random_bools(), None)),
        bool_fixture("bool_rle_runs", || write_bool_rle(&run_bools(), None)),
        bool_fixture("bool_rle_nullable_half", || {
            write_bool_rle(&random_bools(), Some(50))
        }),
    ]
}

/// [`BOOL_ROW_COUNT`] random `BOOLEAN` values.
fn random_bools() -> Vec<bool> {
    sequence(BOOL_ROW_COUNT / 64)
        .flat_map(|word| {
            let word = u64::from_le_bytes(word);
            (0..64).map(move |bit| (word >> bit) & 1 == 1)
        })
        .collect()
}

/// [`BOOL_ROW_COUNT`] `BOOLEAN` values in runs of 1 to 256 of one value, alternating.
fn run_bools() -> Vec<bool> {
    let mut values = Vec::with_capacity(BOOL_ROW_COUNT);
    let mut value = false;
    for word in sequence(BOOL_ROW_COUNT) {
        if values.len() == BOOL_ROW_COUNT {
            break;
        }
        let run = usize::from(word[0]) + 1;
        values.extend(std::iter::repeat_n(
            value,
            run.min(BOOL_ROW_COUNT - values.len()),
        ));
        value = !value;
    }
    values
}

/// A file of `values` as `RLE` `BOOLEAN` rows in version 2 pages, required or with
/// `null_percent` nulls.
fn write_bool_rle(values: &[bool], null_percent: Option<u8>) -> Vec<u8> {
    let properties = properties()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_encoding(Encoding::RLE)
        .set_write_batch_size(1001);
    match null_percent {
        Some(null_percent) => {
            let def = null_mask(BOOL_ROW_COUNT, null_percent);
            write::<BoolType>("optional boolean a", values, Some(&def), properties)
        }
        None => write::<BoolType>("required boolean a", values, None, properties),
    }
}

fn bool_fixture(name: &'static str, write: fn() -> Vec<u8>) -> ColumnFixture {
    ColumnFixture {
        name,
        values_size: BOOL_ROW_COUNT / 8,
        codec: FixtureCodec::Uncompressed,
        has_crc: false,
        bench_utf8: false,
        bench_dict_codes: false,
        write,
    }
}

/// A file of [`BOOL_ROW_COUNT`] random `BOOLEAN` rows, required or with `null_percent`
/// nulls.
fn write_bool(null_percent: Option<u8>) -> Vec<u8> {
    let values = random_bools();
    let properties = properties().set_write_batch_size(1001);
    match null_percent {
        Some(null_percent) => {
            let def = null_mask(BOOL_ROW_COUNT, null_percent);
            write::<BoolType>("optional boolean a", &values, Some(&def), properties)
        }
        None => write::<BoolType>("required boolean a", &values, None, properties),
    }
}

/// `FIXED_LEN_BYTE_ARRAY` entries, read as stored:
/// - `flba16`: required 16-byte values (UUIDs), PLAIN uncompressed. A copy, as `int32` is.
/// - `flba16_nullable_half`: the same, optional, ~50% random nulls. With
///   `flba12_nullable_half`, it measures whether a constant width of 16 earns its place.
/// - `flba16_dict`: required 16-byte values from 256 dictionary entries.
/// - `flba12_nullable_half`, `flba12_dict`: the same two at 12 bytes (`INTERVAL`'s width),
///   which no constant-width kernel covers.
/// - `flba2_nullable_half`: optional 2-byte values (float16), ~50% random nulls.
fn fixed_len_byte_array_column_fixtures() -> [ColumnFixture; 6] {
    [
        flba_fixture("flba16", 16, false, || write_flba(16, None)),
        flba_fixture("flba16_nullable_half", 16, false, || {
            write_flba(16, Some(50))
        }),
        flba_fixture("flba16_dict", 16, true, || write_flba_dict(16)),
        flba_fixture("flba12_nullable_half", 12, false, || {
            write_flba(12, Some(50))
        }),
        flba_fixture("flba12_dict", 12, true, || write_flba_dict(12)),
        flba_fixture("flba2_nullable_half", 2, false, || write_flba(2, Some(50))),
    ]
}

/// An uncompressed entry of `width`-byte rows, as many as fit in [`VALUES_SIZE`].
fn flba_fixture(
    name: &'static str,
    width: usize,
    bench_dict_codes: bool,
    write: fn() -> Vec<u8>,
) -> ColumnFixture {
    ColumnFixture {
        name,
        values_size: VALUES_SIZE / width * width,
        codec: FixtureCodec::Uncompressed,
        has_crc: false,
        bench_utf8: false,
        bench_dict_codes,
        write,
    }
}

/// A PLAIN uncompressed file of `width`-byte rows that do not repeat, as many as fit in
/// [`VALUES_SIZE`], required or with `null_percent` nulls.
fn write_flba(width: usize, null_percent: Option<u8>) -> Vec<u8> {
    let count = VALUES_SIZE / width;
    let bytes: Vec<u8> = sequence(count * width / 8 + 1).flatten().collect();
    let values: Vec<FixedLenByteArray> = bytes
        .chunks_exact(width)
        .take(count)
        .map(|value| FixedLenByteArray::from(ByteArray::from(value.to_vec())))
        .collect();
    let (repetition, def) = match null_percent {
        Some(null_percent) => ("optional", Some(null_mask(count, null_percent))),
        None => ("required", None),
    };
    write::<FixedLenByteArrayType>(
        &format!("{repetition} fixed_len_byte_array({width}) a"),
        &values,
        def.as_deref(),
        properties(),
    )
}

/// A required dictionary-encoded file of `width`-byte rows from 256 entries, as many as
/// fit in [`VALUES_SIZE`].
fn write_flba_dict(width: usize) -> Vec<u8> {
    let count = VALUES_SIZE / width;
    let palette_bytes: Vec<u8> = sequence(256 * width / 8 + 1).flatten().collect();
    let palette: Vec<FixedLenByteArray> = palette_bytes
        .chunks_exact(width)
        .take(256)
        .map(|value| FixedLenByteArray::from(ByteArray::from(value.to_vec())))
        .collect();
    let values: Vec<FixedLenByteArray> = dict_indices(count, 256)
        .map(|index| palette[index].clone())
        .collect();
    write::<FixedLenByteArrayType>(
        &format!("required fixed_len_byte_array({width}) a"),
        &values,
        None,
        dict_properties(),
    )
}

fn gzip() -> WriterPropertiesBuilder {
    properties().set_compression(Compression::GZIP(GzipLevel::default()))
}

fn brotli() -> WriterPropertiesBuilder {
    properties().set_compression(Compression::BROTLI(BrotliLevel::default()))
}

fn gzip_brotli_column_fixtures() -> [ColumnFixture; 6] {
    [
        fixture("int32_gzip", FixtureCodec::Gzip, false, || {
            write::<Int32Type>("required int32 a", &int32_run_values(), None, gzip())
        }),
        fixture("int32_gzip_random", FixtureCodec::Gzip, false, || {
            write::<Int32Type>("required int32 a", &int32_values(), None, gzip())
        }),
        byte_array_fixture(
            "byte_array_short_gzip",
            VALUES_SIZE,
            FixtureCodec::Gzip,
            false,
            || {
                let values = pooled_short_ascii_byte_arrays(VALUES_SIZE);
                write::<ByteArrayType>("required binary a (UTF8)", &values, None, gzip())
            },
        ),
        fixture("int32_brotli", FixtureCodec::Brotli, false, || {
            write::<Int32Type>("required int32 a", &int32_run_values(), None, brotli())
        }),
        fixture("int32_brotli_random", FixtureCodec::Brotli, false, || {
            write::<Int32Type>("required int32 a", &int32_values(), None, brotli())
        }),
        byte_array_fixture(
            "byte_array_short_brotli",
            VALUES_SIZE,
            FixtureCodec::Brotli,
            false,
            || {
                let values = pooled_short_ascii_byte_arrays(VALUES_SIZE);
                write::<ByteArrayType>("required binary a (UTF8)", &values, None, brotli())
            },
        ),
    ]
}

fn crc_column_fixtures() -> [ColumnFixture; 2] {
    [
        fixture("int32_crc", FixtureCodec::Uncompressed, true, || {
            let raw = write::<Int32Type>("required int32 a", &int32_values(), None, properties());
            stamp_page_crcs(&raw)
        }),
        fixture("int32_lz4_raw_crc", FixtureCodec::Lz4Raw, true, || {
            let properties = properties().set_compression(Compression::LZ4_RAW);
            let raw = write::<Int32Type>("required int32 a", &int32_run_values(), None, properties);
            stamp_page_crcs(&raw)
        }),
    ]
}

fn nullable_column_fixtures() -> [ColumnFixture; 6] {
    [
        fixture(
            "int32_nullable_none",
            FixtureCodec::Uncompressed,
            false,
            || {
                let def = null_mask(VALUES_SIZE / 4, 0);
                write::<Int32Type>(
                    "optional int32 a",
                    &int32_values(),
                    Some(&def),
                    properties(),
                )
            },
        ),
        fixture(
            "int32_nullable_sparse",
            FixtureCodec::Uncompressed,
            false,
            || {
                let def = null_mask(VALUES_SIZE / 4, 1);
                write::<Int32Type>(
                    "optional int32 a",
                    &int32_values(),
                    Some(&def),
                    properties(),
                )
            },
        ),
        fixture(
            "int32_nullable_half",
            FixtureCodec::Uncompressed,
            false,
            || {
                let def = null_mask(VALUES_SIZE / 4, 50);
                write::<Int32Type>(
                    "optional int32 a",
                    &int32_values(),
                    Some(&def),
                    properties(),
                )
            },
        ),
        fixture(
            "int32_nullable_dense",
            FixtureCodec::Uncompressed,
            false,
            || {
                let def = null_mask(VALUES_SIZE / 4, 90);
                write::<Int32Type>(
                    "optional int32 a",
                    &int32_values(),
                    Some(&def),
                    properties(),
                )
            },
        ),
        fixture(
            "int64_nullable_half",
            FixtureCodec::Uncompressed,
            false,
            || {
                let def = null_mask(VALUES_SIZE / 8, 50);
                write::<Int64Type>(
                    "optional int64 a",
                    &int64_values(),
                    Some(&def),
                    properties(),
                )
            },
        ),
        fixture(
            "int32_nullable_v2_lz4_raw",
            FixtureCodec::Lz4Raw,
            false,
            || {
                let def = null_mask(VALUES_SIZE / 4, 50);
                let props = properties()
                    .set_writer_version(WriterVersion::PARQUET_2_0)
                    .set_compression(Compression::LZ4_RAW);
                write::<Int32Type>("optional int32 a", &int32_run_values(), Some(&def), props)
            },
        ),
    ]
}

const CONST_STRING_LEN: usize = 10;
const CONST_VALUES_SIZE: usize = (VALUES_SIZE / CONST_STRING_LEN) * CONST_STRING_LEN;

fn byte_array_column_fixtures() -> [ColumnFixture; 6] {
    [
        byte_array_fixture(
            "byte_array_short",
            VALUES_SIZE,
            FixtureCodec::Uncompressed,
            true,
            || {
                let values = ascii_byte_arrays(4, 16, VALUES_SIZE);
                write::<ByteArrayType>("required binary a (UTF8)", &values, None, properties())
            },
        ),
        byte_array_fixture(
            "byte_array_const",
            CONST_VALUES_SIZE,
            FixtureCodec::Uncompressed,
            false,
            || {
                let values = const_ascii_byte_arrays(CONST_STRING_LEN, CONST_VALUES_SIZE);
                write::<ByteArrayType>("required binary a (UTF8)", &values, None, properties())
            },
        ),
        byte_array_fixture(
            "byte_array_long",
            VALUES_SIZE,
            FixtureCodec::Uncompressed,
            true,
            || {
                let values = ascii_byte_arrays(64, 256, VALUES_SIZE);
                write::<ByteArrayType>("required binary a (UTF8)", &values, None, properties())
            },
        ),
        byte_array_fixture(
            "byte_array_utf8",
            VALUES_SIZE,
            FixtureCodec::Uncompressed,
            true,
            || {
                let values = multibyte_utf8_byte_arrays(VALUES_SIZE);
                write::<ByteArrayType>("required binary a (UTF8)", &values, None, properties())
            },
        ),
        byte_array_fixture(
            "byte_array_nullable_half",
            VALUES_SIZE,
            FixtureCodec::Uncompressed,
            false,
            || {
                let values = ascii_byte_arrays(4, 16, VALUES_SIZE);
                let def = null_mask_with_valid_count(values.len(), 50);
                write::<ByteArrayType>(
                    "optional binary a (UTF8)",
                    &values,
                    Some(&def),
                    properties(),
                )
            },
        ),
        byte_array_fixture(
            "byte_array_short_lz4_raw",
            VALUES_SIZE,
            FixtureCodec::Lz4Raw,
            false,
            || {
                let values = pooled_short_ascii_byte_arrays(VALUES_SIZE);
                let props = properties().set_compression(Compression::LZ4_RAW);
                write::<ByteArrayType>("required binary a (UTF8)", &values, None, props)
            },
        ),
    ]
}

fn dictionary_column_fixtures() -> [ColumnFixture; 6] {
    [
        dict_fixture("int32_dict_pow2", FixtureCodec::Uncompressed, false, || {
            let values = int32_dict_values(VALUES_SIZE / 4, 256);
            write::<Int32Type>("required int32 a", &values, None, dict_properties())
        }),
        dict_fixture(
            "int32_dict_nonpow2",
            FixtureCodec::Uncompressed,
            false,
            || {
                let values = int32_dict_values(VALUES_SIZE / 4, 200);
                write::<Int32Type>("required int32 a", &values, None, dict_properties())
            },
        ),
        dict_fixture(
            "int32_dict_large",
            FixtureCodec::Uncompressed,
            false,
            || {
                let values = int32_dict_values(VALUES_SIZE / 4, 65_000);
                write::<Int32Type>("required int32 a", &values, None, dict_properties())
            },
        ),
        dict_fixture(
            "int32_dict_nullable_half",
            FixtureCodec::Uncompressed,
            false,
            || {
                let def = null_mask(VALUES_SIZE / 4, 50);
                let values = int32_dict_values(VALUES_SIZE / 4, 256);
                write::<Int32Type>("optional int32 a", &values, Some(&def), dict_properties())
            },
        ),
        dict_fixture(
            "byte_array_dict_short",
            FixtureCodec::Uncompressed,
            true,
            || {
                let values = dict_short_ascii_byte_arrays(VALUES_SIZE, 200);
                write::<ByteArrayType>("required binary a (UTF8)", &values, None, dict_properties())
            },
        ),
        dict_fixture(
            "byte_array_dict_nullable_half",
            FixtureCodec::Uncompressed,
            false,
            || {
                let values = dict_short_ascii_byte_arrays(VALUES_SIZE, 200);
                let def = null_mask_with_valid_count(values.len(), 50);
                write::<ByteArrayType>(
                    "optional binary a (UTF8)",
                    &values,
                    Some(&def),
                    dict_properties(),
                )
            },
        ),
    ]
}

/// Repeatable `int32` values drawn from exactly `distinct` dictionary entries.
fn int32_dict_values(count: usize, distinct: usize) -> Vec<i32> {
    let palette: Vec<i32> = sequence(distinct)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    dict_indices(count, distinct)
        .map(|index| palette[index])
        .collect()
}

/// Repeatable indices into `distinct` dictionary entries, each row group starting with
/// every entry once so its dictionary holds all of them.
fn dict_indices(count: usize, distinct: usize) -> impl Iterator<Item = usize> {
    let per_rg = count.div_ceil(ROW_GROUP_COUNT);
    let mut state = 0x7F4A_7C15_9E37_79B9_u64;
    (0..count).map(move |i| {
        let rg_pos = i % per_rg;
        if rg_pos < distinct {
            rg_pos
        } else {
            usize::try_from(next_lcg(&mut state) % (distinct as u64)).unwrap_or(0)
        }
    })
}

/// Repeatable short ASCII strings (4..=16 bytes) drawn from `distinct` dictionary entries,
/// totaling exactly `total_bytes` of decoded string data.
fn dict_short_ascii_byte_arrays(total_bytes: usize, distinct: usize) -> Vec<ByteArray> {
    let pool: Vec<ByteArray> = ascii_byte_arrays(4, 16, distinct * 20)
        .into_iter()
        .take(distinct)
        .collect();
    assert_eq!(pool.len(), distinct);
    let mut out = Vec::with_capacity(total_bytes / 10 + 1);
    let mut state = 0xBF58_476D_1CE4_E5B9_u64;
    let mut pos = 0_usize;
    let mut idx_seed = 0_usize;
    while pos < total_bytes {
        let rem = total_bytes - pos;
        let pick = if idx_seed < distinct {
            let p = &pool[idx_seed];
            idx_seed += 1;
            p
        } else {
            &pool[usize::try_from(next_lcg(&mut state) % (distinct as u64)).unwrap_or(0)]
        };
        if pick.len() <= rem {
            out.push(pick.clone());
            pos += pick.len();
        } else {
            // Find an existing entry of length `<= rem` or pad with a 1-byte slice so total
            // decoded bytes is exact without creating a long outlier string.
            let short = pool
                .iter()
                .find(|s| s.len() == rem)
                .cloned()
                .unwrap_or_else(|| pick.slice(0, rem));
            out.push(short);
            pos = total_bytes;
        }
    }
    out
}

/// Dictionary-encoded (`RLE_DICTIONARY`), V2, uncompressed, with a generous dictionary
/// page cap so every row group stays 100% dictionary-encoded.
fn dict_properties() -> WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_dictionary_enabled(true)
        .set_dictionary_page_size_limit(4 << 20)
        .set_compression(Compression::UNCOMPRESSED)
        .set_statistics_enabled(EnabledStatistics::None)
}

/// Advances a 64-bit LCG state and returns the mixed output word.
fn next_lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state ^ (*state >> 29)
}

/// Repeatable LCG output sequence seeded with `seed`.
fn lcg_sequence(count: usize, seed: u64) -> impl Iterator<Item = u64> {
    let mut state = seed;
    (0..count).map(move |_| next_lcg(&mut state))
}

/// Repeatable definition levels (`0` = null, `1` = valid) with approximately
/// `null_percent` percent nulls.
fn null_mask(count: usize, null_percent: u8) -> Vec<i16> {
    if null_percent == 0 {
        return vec![1; count];
    }
    if null_percent >= 100 {
        return vec![0; count];
    }
    let threshold = (u32::from(null_percent) * 65_536) / 100;
    lcg_sequence(count, 0xD1B5_4A32_D192_ED03_u64)
        .map(|word| i16::from(u32::from((word & 0xFFFF) as u16) >= threshold))
        .collect()
}

/// Repeatable definition levels (`0` = null, `1` = valid) with approximately
/// `null_percent` percent nulls and **exactly** `valid_count` ones, so every dense value
/// in a pre-sized `BYTE_ARRAY` slice is consumed cleanly.
fn null_mask_with_valid_count(valid_count: usize, null_percent: u8) -> Vec<i16> {
    let threshold = (u32::from(null_percent) * 65_536) / 100;
    let mut def = Vec::with_capacity(valid_count.saturating_mul(2));
    let mut state = 0xD1B5_4A32_D192_ED03_u64;
    let mut valid_seen = 0_usize;
    while valid_seen < valid_count {
        let is_valid = u32::from((next_lcg(&mut state) & 0xFFFF) as u16) >= threshold;
        def.push(i16::from(is_valid));
        valid_seen += usize::from(is_valid);
    }
    def
}

/// Repeatable printable ASCII byte arrays whose lengths vary uniformly across
/// `min_len..=max_len`, totaling exactly `total_bytes` of string data.
fn ascii_byte_arrays(min_len: usize, max_len: usize, total_bytes: usize) -> Vec<ByteArray> {
    const ALPHABET: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_";
    let span = (max_len - min_len + 1) as u64;
    let mean = usize::midpoint(min_len, max_len);
    let mut backing = vec![0_u8; total_bytes];
    let mut state = 0x517C_C1B7_2722_0A95_u64;
    for chunk in backing.chunks_mut(8) {
        let mut w = next_lcg(&mut state);
        for slot in chunk {
            *slot = ALPHABET[usize::from((w & 63) as u8)];
            w >>= 6;
        }
    }
    let backing = ByteArray::from(backing);
    let mut out = Vec::with_capacity(total_bytes / mean.max(1) + 1);
    let mut len_state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut pos = 0_usize;
    while pos < total_bytes {
        let want = min_len + usize::try_from(next_lcg(&mut len_state) % span).unwrap_or(0);
        let len = want.min(total_bytes - pos);
        out.push(backing.slice(pos, len));
        pos += len;
    }
    out
}

/// Repeatable constant-length `len`-byte ASCII strings (ISO-date style `YYYY-MM-DD`),
/// totaling `total_bytes` (must be a multiple of `len`).
fn const_ascii_byte_arrays(len: usize, total_bytes: usize) -> Vec<ByteArray> {
    assert_eq!(total_bytes % len, 0);
    let count = total_bytes / len;
    let mut backing = Vec::with_capacity(total_bytes);
    let mut state = 0xA076_1D64_78BD_642F_u64;
    for _ in 0..count {
        let word = next_lcg(&mut state);
        let year = 2000 + (word % 30) as u32;
        let month = 1 + ((word >> 8) % 12) as u32;
        let day = 1 + ((word >> 16) % 28) as u32;
        let date = [
            b'0' + ((year / 1000) % 10) as u8,
            b'0' + ((year / 100) % 10) as u8,
            b'0' + ((year / 10) % 10) as u8,
            b'0' + (year % 10) as u8,
            b'-',
            b'0' + ((month / 10) % 10) as u8,
            b'0' + (month % 10) as u8,
            b'-',
            b'0' + ((day / 10) % 10) as u8,
            b'0' + (day % 10) as u8,
        ];
        backing.extend_from_slice(&date[..len]);
    }
    let backing = ByteArray::from(backing);
    (0..count).map(|i| backing.slice(i * len, len)).collect()
}

/// Repeatable multi-byte UTF-8 strings (mixed 1-, 2-, 3-, and 4-byte code points)
/// totaling exactly `total_bytes` of valid UTF-8 string data.
fn multibyte_utf8_byte_arrays(total_bytes: usize) -> Vec<ByteArray> {
    // 16 distinct valid UTF-8 strings (8..=24 bytes) mixing ASCII, Latin, Greek, CJK, and emoji.
    const POOL: [&str; 16] = [
        "café_résumé",
        "München_2026",
        "Ελλάδα_αβγ",
        "東京タワー_01",
        "日本語テキスト",
        "rust🦀parkay",
        "naïve_façade",
        "Привет_мир!",
        "한국어_문자열",
        "crème_brûlée",
        "🚀fast_read⚡",
        "São_Paulo_BR",
        "Zürich_CH_80",
        "αβγδεζηθ",
        "データ分析処理",
        "über_straße!",
    ];
    let pool_bytes: Vec<ByteArray> = POOL.iter().map(|&s| ByteArray::from(s)).collect();
    let mut out = Vec::with_capacity(total_bytes / 14 + 1);
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut pos = 0_usize;
    while pos < total_bytes {
        let word = next_lcg(&mut state);
        let rem = total_bytes - pos;
        let pick = &pool_bytes[usize::from((word & 15) as u8)];
        if pick.len() <= rem {
            out.push(pick.clone());
            pos += pick.len();
        } else {
            // Pad the final string with ASCII 'a' so total_bytes is exact and valid UTF-8.
            out.push(ByteArray::from(vec![b'a'; rem]));
            pos = total_bytes;
        }
    }
    out
}

/// Repeatable short ASCII strings (4..=16 bytes) drawn from a 64-entry pool with short
/// runs, so LZ4 achieves realistic compression on a PLAIN byte-array column.
fn pooled_short_ascii_byte_arrays(total_bytes: usize) -> Vec<ByteArray> {
    let pool: Vec<ByteArray> = ascii_byte_arrays(4, 16, 4096)
        .into_iter()
        .take(64)
        .collect();
    let mut out = Vec::with_capacity(total_bytes / 10 + 1);
    let mut state = 0x94D0_49BB_1331_11EB_u64;
    let mut pos = 0_usize;
    while pos < total_bytes {
        let word = next_lcg(&mut state);
        let pick = &pool[usize::from((word & 63) as u8)];
        let run = usize::from(((word >> 8) & 3) as u8) + 1;
        for _ in 0..run {
            let rem = total_bytes - pos;
            if rem == 0 {
                break;
            }
            if pick.len() <= rem {
                out.push(pick.clone());
                pos += pick.len();
            } else {
                out.push(pick.slice(0, rem));
                pos = total_bytes;
            }
        }
    }
    out
}

/// Values from a set of 64, each repeated between one and eight times: the kind of
/// repetition a general-purpose codec finds in a column of codes or categories.
fn int32_run_values() -> Vec<i32> {
    let mut values = Vec::with_capacity(VALUES_SIZE / 4);
    let mut random = sequence(usize::MAX);
    while values.len() < VALUES_SIZE / 4 {
        let [value, run, ..] = random.next().unwrap_or_default();
        let run_len = usize::from(run % 8) + 1;
        let room = VALUES_SIZE / 4 - values.len();
        values.extend(std::iter::repeat_n(
            i32::from(value % 64) * 1000,
            run_len.min(room),
        ));
    }
    values
}

fn int32_values() -> Vec<i32> {
    sequence(VALUES_SIZE / 4)
        .map(|value| i32::from_le_bytes([value[0], value[1], value[2], value[3]]))
        .collect()
}

fn int64_values() -> Vec<i64> {
    sequence(VALUES_SIZE / 8).map(i64::from_le_bytes).collect()
}

/// A repeatable sequence of values that do not compress or repeat.
fn sequence(count: usize) -> impl Iterator<Item = [u8; 8]> {
    lcg_sequence(count, 0x9E37_79B9_7F4A_7C15_u64).map(u64::to_le_bytes)
}

/// PLAIN, uncompressed, and without statistics, which no workload here reads.
fn properties() -> WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN)
        .set_compression(Compression::UNCOMPRESSED)
        .set_statistics_enabled(EnabledStatistics::None)
}

/// Writes one column declared as `column`, split evenly over [`ROW_GROUP_COUNT`] row
/// groups. When `def_levels` is `Some`, each row group takes its slice of definition
/// levels (`0` = null, `1` = valid) and draws the matching count of dense values from
/// `values`.
fn write<T: DataType>(
    column: &str,
    values: &[T::T],
    def_levels: Option<&[i16]>,
    properties: WriterPropertiesBuilder,
) -> Vec<u8> {
    write_with_schema::<T>(
        &format!("message m {{ {column}; }}"),
        values,
        def_levels,
        properties,
    )
}

/// Writes a single-leaf file with schema `message_schema`, split evenly over
/// [`ROW_GROUP_COUNT`] row groups. When `def_levels` is `Some`, each row group counts
/// rows at the leaf's maximum definition level to slice dense values from `values`.
#[expect(
    clippy::expect_used,
    reason = "benchmark setup should panic on a fixture that cannot be written"
)]
fn write_with_schema<T: DataType>(
    message_schema: &str,
    values: &[T::T],
    def_levels: Option<&[i16]>,
    properties: WriterPropertiesBuilder,
) -> Vec<u8> {
    let schema = Arc::new(parse_message_type(message_schema).expect("the schema is well-formed"));
    let max_def = SchemaDescriptor::new(Arc::clone(&schema))
        .column(0)
        .max_def_level();
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, Arc::new(properties.build()))
        .expect("the writer accepts the schema");
    let row_count = def_levels.map_or(values.len(), <[i16]>::len);
    let row_group_rows = row_count.div_ceil(ROW_GROUP_COUNT);
    let mut value_offset = 0_usize;
    let mut row_offset = 0_usize;
    while row_offset < row_count {
        let row_end = (row_offset + row_group_rows).min(row_count);
        let rg_defs = def_levels.map(|levels| &levels[row_offset..row_end]);
        let rg_value_count = rg_defs.map_or(row_end - row_offset, |levels| {
            levels.iter().filter(|&&d| d == max_def).count()
        });
        let rg_values = &values[value_offset..value_offset + rg_value_count];
        value_offset += rg_value_count;
        row_offset = row_end;

        let mut row_group = writer.next_row_group().expect("a row group starts");
        let mut column_writer = row_group
            .next_column()
            .expect("the column starts")
            .expect("the schema has one column");
        column_writer
            .typed::<T>()
            .write_batch(rg_values, rg_defs, None)
            .expect("the values are written");
        column_writer.close().expect("the column closes");
        row_group.close().expect("the row group closes");
    }
    writer.close().expect("the file closes");
    file
}

/// Rewrites a single-column Parquet file written by arrow-rs so every `PageHeader`
/// carries a valid IEEE CRC-32 checksum (field 4) over its stored page body, and
/// updates chunk offsets and compressed sizes in the footer.
#[expect(
    clippy::expect_used,
    reason = "benchmark setup should panic on malformed generated fixtures"
)]
fn stamp_page_crcs(raw: &[u8]) -> Vec<u8> {
    let footer_len = u32::from_le_bytes(
        raw[raw.len() - 8..raw.len() - 4]
            .try_into()
            .expect("footer length"),
    ) as usize;
    let footer_start = raw.len() - 8 - footer_len;
    let metadata = ParquetMetaDataReader::decode_metadata(&raw[footer_start..raw.len() - 8])
        .expect("generated metadata decodes");

    let mut out = Vec::with_capacity(raw.len() + 8192);
    out.extend_from_slice(b"PAR1");

    let mut updated_row_groups = Vec::with_capacity(metadata.num_row_groups());
    for row_group in metadata.row_groups() {
        assert_eq!(row_group.num_columns(), 1);
        let col = row_group.column(0);
        let old_start = usize::try_from(col.data_page_offset()).expect("offset fits");
        let old_end = old_start + usize::try_from(col.compressed_size()).expect("size fits");
        let new_start = i64::try_from(out.len()).expect("new offset fits");

        let mut pos = old_start;
        while pos < old_end {
            let (header_len, compressed_size) = parse_page_header_extent(&raw[pos..old_end]);
            let header = &raw[pos..pos + header_len];
            assert_eq!(header.last(), Some(&0x00), "Thrift struct ends with stop");
            let body_start = pos + header_len;
            let body_end = body_start + compressed_size;
            let body = &raw[body_start..body_end];
            let crc = crc32fast::hash(body).cast_signed();

            // Keep all existing header fields, then append field 4 (`crc: i32`) using
            // Thrift Compact explicit-field-ID syntax before the struct stop byte.
            out.extend_from_slice(&header[..header.len() - 1]);
            out.push(0x05); // delta = 0, type = 5 (I32)
            write_zigzag_i32(&mut out, 4);
            write_zigzag_i32(&mut out, crc);
            out.push(0x00); // outer PageHeader stop byte
            out.extend_from_slice(body);
            pos = body_end;
        }

        let new_compressed_size = i64::try_from(out.len()).expect("end fits") - new_start;
        let updated_col = col
            .clone()
            .into_builder()
            .set_data_page_offset(new_start)
            .set_total_compressed_size(new_compressed_size)
            .build()
            .expect("column chunk metadata builds");
        let updated_rg = row_group
            .clone()
            .into_builder()
            .set_column_metadata(vec![updated_col])
            .set_file_offset(new_start)
            .build()
            .expect("row group metadata builds");
        updated_row_groups.push(updated_rg);
    }

    let updated = metadata
        .into_builder()
        .set_row_groups(updated_row_groups)
        .build();
    ParquetMetaDataWriter::new(&mut out, &updated)
        .finish()
        .expect("updated metadata writes");
    out
}

/// Walks a Thrift Compact `PageHeader` generated by `write`, returning `(header_len,
/// compressed_page_size)`.
#[expect(
    clippy::expect_used,
    reason = "generated headers are well-formed Thrift Compact"
)]
fn parse_page_header_extent(input: &[u8]) -> (usize, usize) {
    let mut pos = 0_usize;
    let mut field_id = 0_i16;
    let mut compressed_size = None;
    loop {
        let byte = input[pos];
        pos += 1;
        if byte == 0 {
            break;
        }
        let delta = i16::from(byte >> 4);
        let field_type = byte & 0x0F;
        field_id = if delta == 0 {
            i16::try_from(read_zigzag_i64(input, &mut pos)).expect("field id fits")
        } else {
            field_id + delta
        };
        if field_id == 3 && field_type == 5 {
            let value = read_zigzag_i64(input, &mut pos);
            compressed_size = Some(usize::try_from(value).expect("compressed size fits"));
        } else {
            skip_thrift_value(input, &mut pos, field_type);
        }
    }
    (pos, compressed_size.expect("field 3 compressed_page_size"))
}

fn skip_thrift_value(input: &[u8], pos: &mut usize, field_type: u8) {
    match field_type {
        // Bool true/false carry no payload.
        1 | 2 => {}
        // Byte.
        3 => *pos += 1,
        // I16, I32, I64 varints.
        4..=6 => {
            let _ = read_u64_varint(input, pos);
        }
        // Double.
        7 => *pos += 8,
        // Binary / string.
        8 => {
            let len = usize::try_from(read_u64_varint(input, pos)).unwrap_or(0);
            *pos += len;
        }
        // List / set.
        9 | 10 => {
            let header = input[*pos];
            *pos += 1;
            let elem_type = header & 0x0F;
            let count = if (header >> 4) == 0x0F {
                usize::try_from(read_u64_varint(input, pos)).unwrap_or(0)
            } else {
                usize::from(header >> 4)
            };
            for _ in 0..count {
                skip_thrift_value(input, pos, elem_type);
            }
        }
        // Struct.
        12 => loop {
            let byte = input[*pos];
            *pos += 1;
            if byte == 0 {
                break;
            }
            if (byte >> 4) == 0 {
                let _ = read_u64_varint(input, pos);
            }
            skip_thrift_value(input, pos, byte & 0x0F);
        },
        other => panic!("unexpected Thrift compact type {other} in generated PageHeader"),
    }
}

fn read_u64_varint(input: &[u8], pos: &mut usize) -> u64 {
    let mut value = 0_u64;
    let mut shift = 0_u32;
    loop {
        let byte = input[*pos];
        *pos += 1;
        value |= u64::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return value;
        }
        shift += 7;
    }
}

fn read_zigzag_i64(input: &[u8], pos: &mut usize) -> i64 {
    let n = read_u64_varint(input, pos);
    ((n >> 1).cast_signed()) ^ (-((n & 1).cast_signed()))
}

fn write_zigzag_i32(out: &mut Vec<u8>, value: i32) {
    let mut n = ((value << 1) ^ (value >> 31)).cast_unsigned();
    loop {
        let byte = (n & 0x7F) as u8;
        n >>= 7;
        if n == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// `ALP` entries, uncompressed, each as many rows as fit in [`VALUES_SIZE`] (16M `FLOAT`
/// or 8M `DOUBLE`), written with arrow-rs's `Encoding::ALP` (1,024-element vectors):
/// - `float_alp`, `double_alp`: required clean decimal measurements (0% exceptions, narrow
///   bit-packed deltas).
/// - `float_alp_exceptions`, `double_alp_exceptions`: required decimals with ~5% IEEE-754
///   exceptions (custom NaN payloads, `-0.0`, `±Inf`, high-precision values) patched per
///   vector.
/// - `float_alp_nullable_half`, `double_alp_nullable_half`: optional with ~50% random
///   nulls and ~2% exceptions, testing stack-staged dense ALP decode + spread.
fn alp_column_fixtures() -> [ColumnFixture; 6] {
    [
        flba_fixture("float_alp", 4, false, || {
            write_alp::<FloatType>("float", &alp_float_values(0), None)
        }),
        flba_fixture("float_alp_exceptions", 4, false, || {
            write_alp::<FloatType>("float", &alp_float_values(20), None)
        }),
        flba_fixture("float_alp_nullable_half", 4, false, || {
            let def = null_mask(VALUES_SIZE / 4, 50);
            write_alp::<FloatType>("float", &alp_float_values(50), Some(&def))
        }),
        flba_fixture("double_alp", 8, false, || {
            write_alp::<DoubleType>("double", &alp_double_values(0), None)
        }),
        flba_fixture("double_alp_exceptions", 8, false, || {
            write_alp::<DoubleType>("double", &alp_double_values(20), None)
        }),
        flba_fixture("double_alp_nullable_half", 8, false, || {
            let def = null_mask(VALUES_SIZE / 8, 50);
            write_alp::<DoubleType>("double", &alp_double_values(50), Some(&def))
        }),
    ]
}

/// An `ALP` file of `values`, declared `type_name`, required or with `def_levels`.
fn write_alp<T: DataType>(type_name: &str, values: &[T::T], def_levels: Option<&[i16]>) -> Vec<u8> {
    let repetition = if def_levels.is_some() {
        "optional"
    } else {
        "required"
    };
    let properties = properties().set_encoding(Encoding::ALP);
    write::<T>(
        &format!("{repetition} {type_name} a"),
        values,
        def_levels,
        properties,
    )
}

/// Decimal `FLOAT` values (`±81.92`, 2 decimal places); when `exception_every > 0`, one
/// value in every `exception_every` is replaced by an IEEE-754 exception (NaN payload,
/// `-0.0`, `±Inf`, or an unrepresentable high-precision value).
fn alp_float_values(exception_every: usize) -> Vec<f32> {
    const SPECIALS: [u32; 6] = [
        0x7FC0_DEAD,
        0xFFC0_0001,
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        (-0.0_f32).to_bits(),
        std::f32::consts::PI.to_bits(),
    ];
    lcg_sequence(VALUES_SIZE / 4, 0xA1B2_C3D4_E5F6_0718)
        .enumerate()
        .map(|(index, word)| {
            if exception_every > 0 && index % exception_every == 0 {
                f32::from_bits(SPECIALS[(index / exception_every) % SPECIALS.len()])
            } else {
                let cents = i32::try_from(word & 0x3FFF).unwrap_or(0) - 8192;
                #[expect(clippy::cast_precision_loss, reason = "benchmark fixture generator")]
                {
                    (cents as f32) * 0.01
                }
            }
        })
        .collect()
}

/// Decimal `DOUBLE` values (`±52.4288`, 4 decimal places); when `exception_every > 0`,
/// one value in every `exception_every` is replaced by an IEEE-754 exception.
fn alp_double_values(exception_every: usize) -> Vec<f64> {
    const SPECIALS: [u64; 6] = [
        0x7FF8_00DE_ADBE_EF00,
        0xFFF8_0000_0000_0001,
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        (-0.0_f64).to_bits(),
        std::f64::consts::PI.to_bits(),
    ];
    lcg_sequence(VALUES_SIZE / 8, 0x1928_3746_5564_7382)
        .enumerate()
        .map(|(index, word)| {
            if exception_every > 0 && index % exception_every == 0 {
                f64::from_bits(SPECIALS[(index / exception_every) % SPECIALS.len()])
            } else {
                let units = (word & 0xF_FFFF).cast_signed() - 524_288;
                #[expect(clippy::cast_precision_loss, reason = "benchmark fixture generator")]
                {
                    (units as f64) * 0.0001
                }
            }
        })
        .collect()
}

/// Repeated-column benchmark entries (Step 4b), each decoding [`VALUES_SIZE`] bytes of
/// leaf values across [`ROW_GROUP_COUNT`] row groups.
fn repeated_column_fixtures() -> [ColumnFixture; 6] {
    const LIST_OPT_I32: &str = "message m { optional group items (LIST) { repeated group list { optional int32 element; } } }";
    const LIST_REQ_I32: &str = "message m { optional group items (LIST) { repeated group list { required int32 element; } } }";
    const LIST_OPT_STR: &str = "message m { optional group items (LIST) { repeated group list { optional binary element (UTF8); } } }";
    const LIST_LIST_I32: &str = "message m { optional group outer (LIST) { repeated group list { \
        optional group inner (LIST) { repeated group list { optional int32 element; } } } } }";

    [
        fixture(
            "list_int32_short",
            FixtureCodec::Uncompressed,
            false,
            || write_list_int32_short(LIST_OPT_I32, properties()),
        ),
        fixture("list_int32_long", FixtureCodec::Uncompressed, false, || {
            write_list_int32_long(LIST_REQ_I32, properties())
        }),
        fixture(
            "list_int32_null_runs",
            FixtureCodec::Uncompressed,
            false,
            || write_list_int32_null_runs(LIST_OPT_I32, properties()),
        ),
        fixture(
            "list_byte_array_short",
            FixtureCodec::Uncompressed,
            false,
            || write_list_byte_array_short(LIST_OPT_STR, properties()),
        ),
        fixture("list_list_int32", FixtureCodec::Uncompressed, false, || {
            write_list_list_int32(LIST_LIST_I32, properties())
        }),
        fixture(
            "list_int32_short_v2_lz4_raw",
            FixtureCodec::Lz4Raw,
            false,
            || {
                write_list_int32_short(
                    LIST_OPT_I32,
                    properties()
                        .set_writer_version(WriterVersion::PARQUET_2_0)
                        .set_compression(Compression::LZ4_RAW),
                )
            },
        ),
    ]
}

#[expect(clippy::expect_used, reason = "benchmark fixture writer")]
fn write_repeated_with_schema<T: DataType>(
    schema_text: &str,
    values: &[T::T],
    def_levels: &[i16],
    rep_levels: &[i16],
    props: WriterPropertiesBuilder,
) -> Vec<u8> {
    let schema = Arc::new(parse_message_type(schema_text).expect("valid fixture schema"));
    let mut file = Vec::new();
    let mut writer =
        SerializedFileWriter::new(&mut file, schema, Arc::new(props.build())).expect("writer");
    let total_entries = rep_levels.len();
    // Split on row boundaries (`rep == 0`) across `ROW_GROUP_COUNT` row groups.
    let target_per_rg = total_entries.div_ceil(ROW_GROUP_COUNT);
    let mut entry_start = 0_usize;
    let mut val_start = 0_usize;
    let def_max = def_levels.iter().copied().max().unwrap_or(0);
    for rg in 0..ROW_GROUP_COUNT {
        let mut entry_end = if rg + 1 == ROW_GROUP_COUNT {
            total_entries
        } else {
            (entry_start + target_per_rg).min(total_entries)
        };
        while entry_end < total_entries && rep_levels[entry_end] != 0 {
            entry_end += 1;
        }
        if entry_start >= entry_end {
            break;
        }
        let val_count = def_levels[entry_start..entry_end]
            .iter()
            .filter(|&&d| d == def_max)
            .count();
        let mut row_group = writer.next_row_group().expect("row group");
        let mut col = row_group
            .next_column()
            .expect("next column")
            .expect("column");
        col.typed::<T>()
            .write_batch(
                &values[val_start..val_start + val_count],
                Some(&def_levels[entry_start..entry_end]),
                Some(&rep_levels[entry_start..entry_end]),
            )
            .expect("write batch");
        col.close().expect("close column");
        row_group.close().expect("close row group");
        entry_start = entry_end;
        val_start += val_count;
    }
    writer.close().expect("close writer");
    file
}

fn write_list_int32_short(schema: &str, props: WriterPropertiesBuilder) -> Vec<u8> {
    let target_slots = VALUES_SIZE / 4;
    let mut reps = Vec::with_capacity(target_slots + target_slots / 4);
    let mut defs = Vec::with_capacity(target_slots + target_slots / 4);
    let mut vals = Vec::with_capacity(target_slots);
    let mut slots = 0_usize;
    let mut rng = lcg_sequence(usize::MAX, 0x4B01_1234_5678_9ABC);
    while slots < target_slots {
        let r = rng.next().unwrap_or(0);
        match r % 10 {
            0 => {
                reps.push(0);
                defs.push(0);
            }
            1 => {
                reps.push(0);
                defs.push(1);
            }
            _ => {
                let len = usize::try_from((r >> 4) % 7 + 1)
                    .unwrap_or(1)
                    .min(target_slots - slots);
                for i in 0..len {
                    reps.push(i16::from(i != 0));
                    let v = rng.next().unwrap_or(0);
                    if v.is_multiple_of(10) {
                        defs.push(2);
                    } else {
                        defs.push(3);
                        vals.push(i32::try_from(v & 0x7FFF_FFFF).unwrap_or(0));
                    }
                    slots += 1;
                }
            }
        }
    }
    write_repeated_with_schema::<Int32Type>(schema, &vals, &defs, &reps, props)
}

fn write_list_int32_long(schema: &str, props: WriterPropertiesBuilder) -> Vec<u8> {
    let target_slots = VALUES_SIZE / 4;
    let list_len = 256_usize;
    let mut reps = Vec::with_capacity(target_slots);
    let defs = vec![2_i16; target_slots];
    let vals: Vec<i32> = lcg_sequence(target_slots, 0x4B02_1234_5678_9ABC)
        .map(|w| i32::try_from(w & 0x7FFF_FFFF).unwrap_or(0))
        .collect();
    for i in 0..target_slots {
        reps.push(i16::from(i % list_len != 0));
    }
    write_repeated_with_schema::<Int32Type>(schema, &vals, &defs, &reps, props)
}

fn write_list_int32_null_runs(schema: &str, props: WriterPropertiesBuilder) -> Vec<u8> {
    let target_entries = VALUES_SIZE / 4;
    let mut reps = Vec::with_capacity(target_entries);
    let mut defs = Vec::with_capacity(target_entries);
    let mut vals = Vec::new();
    let mut rng = lcg_sequence(usize::MAX, 0x4B03_1234_5678_9ABC);
    while reps.len() < target_entries {
        let r = rng.next().unwrap_or(0);
        let rem = target_entries - reps.len();
        match r % 10 {
            0..=4 => {
                let run = 64_usize.min(rem);
                reps.extend(std::iter::repeat_n(0_i16, run));
                defs.extend(std::iter::repeat_n(0_i16, run));
            }
            5..=8 => {
                let run = 64_usize.min(rem);
                reps.extend(std::iter::repeat_n(0_i16, run));
                defs.extend(std::iter::repeat_n(1_i16, run));
            }
            _ => {
                let len = 4_usize.min(rem);
                for i in 0..len {
                    reps.push(i16::from(i != 0));
                    defs.push(3);
                    vals.push(i32::try_from(rng.next().unwrap_or(0) & 0x7FFF_FFFF).unwrap_or(0));
                }
            }
        }
    }
    write_repeated_with_schema::<Int32Type>(schema, &vals, &defs, &reps, props)
}

fn write_list_byte_array_short(schema: &str, props: WriterPropertiesBuilder) -> Vec<u8> {
    let mut reps = Vec::new();
    let mut defs = Vec::new();
    let mut vals = Vec::new();
    let mut bytes_written = 0_usize;
    let mut rng = lcg_sequence(usize::MAX, 0x4B04_1234_5678_9ABC);
    while bytes_written < VALUES_SIZE {
        let r = rng.next().unwrap_or(0);
        match r % 10 {
            0 => {
                reps.push(0);
                defs.push(0);
            }
            1 => {
                reps.push(0);
                defs.push(1);
            }
            _ => {
                let len = usize::try_from((r >> 4) % 6 + 1).unwrap_or(1);
                for i in 0..len {
                    reps.push(i16::from(i != 0));
                    let v = rng.next().unwrap_or(0);
                    if v.is_multiple_of(10) {
                        defs.push(2);
                    } else {
                        defs.push(3);
                        let slen = usize::try_from((v >> 8) % 13 + 4).unwrap_or(4);
                        let s = vec![b'a' + u8::try_from(v % 26).unwrap_or(0); slen];
                        bytes_written += slen;
                        vals.push(ByteArray::from(s));
                    }
                }
            }
        }
    }
    write_repeated_with_schema::<ByteArrayType>(schema, &vals, &defs, &reps, props)
}

fn write_list_list_int32(schema: &str, props: WriterPropertiesBuilder) -> Vec<u8> {
    let target_slots = VALUES_SIZE / 4;
    let mut reps = Vec::with_capacity(target_slots + target_slots / 4);
    let mut defs = Vec::with_capacity(target_slots + target_slots / 4);
    let mut vals = Vec::with_capacity(target_slots);
    let mut slots = 0_usize;
    let mut rng = lcg_sequence(usize::MAX, 0x4B05_1234_5678_9ABC);
    while slots < target_slots {
        let r = rng.next().unwrap_or(0);
        let outer_len = usize::try_from((r >> 4) % 4 + 1).unwrap_or(1);
        for o in 0..outer_len {
            if slots >= target_slots {
                break;
            }
            let inner_len = usize::try_from((rng.next().unwrap_or(0) >> 4) % 4 + 1)
                .unwrap_or(1)
                .min(target_slots - slots);
            for i in 0..inner_len {
                let rep = if o == 0 && i == 0 {
                    0
                } else if i == 0 {
                    1
                } else {
                    2
                };
                reps.push(rep);
                defs.push(5);
                vals.push(i32::try_from(rng.next().unwrap_or(0) & 0x7FFF_FFFF).unwrap_or(0));
                slots += 1;
            }
        }
    }
    write_repeated_with_schema::<Int32Type>(schema, &vals, &defs, &reps, props)
}
