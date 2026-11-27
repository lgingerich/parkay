//! Files for the column-read benchmarks (`benches/column.rs`), written by arrow-rs in
//! memory when a benchmark starts.
//!
//! Each entry is one file with one column, shaped to bring out one cost of reading a
//! column chunk. Entries are added as the reader learns to read more: so far every one
//! is a required fixed-width column stored PLAIN, uncompressed or compressed with Snappy,
//! Zstd, or LZ4 raw, with or without per-page CRC-32 checksums, which is what
//! `parkay::column` reads.

use std::sync::Arc;

use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::data_type::{DataType, Int32Type, Int64Type};
use parquet::file::metadata::{ParquetMetaDataReader, ParquetMetaDataWriter};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterPropertiesBuilder};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

/// Bytes of decoded values in every entry: enough that a read does not fit in a core's
/// own caches, as a scan of a real column does not.
const VALUES_SIZE: usize = 64 << 20;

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

/// The corpus of the column-read benchmarks.
///
/// - `int32`: 4-byte values in pages of the writer's default size
///   ([`PAGE_ROW_COUNT_DEFAULT`] rows, 80 KiB). The plainest read there is: a copy, with
///   a page header now and then.
/// - `int64`: the same with 8-byte values, so pages of 160 KiB.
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
/// - `int32_crc`: `int32` with valid per-page CRC-32 checksums stamped into every page
///   header. Measures CRC cost against the memory-copy floor.
/// - `int32_lz4_raw_crc`: `int32_lz4_raw` with valid per-page CRC-32 checksums. Measures
///   CRC cost beside the fastest codec.
/// - `int32_zstd_crc`: `int32_zstd` with valid per-page CRC-32 checksums. Measures CRC
///   cost beside a heavier codec.
#[must_use]
pub fn column_fixtures() -> Vec<ColumnFixture> {
    vec![
        ColumnFixture {
            name: "int32",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Uncompressed,
            has_crc: false,
            write: || write::<Int32Type>("required int32 a", &int32_values(), properties()),
        },
        ColumnFixture {
            name: "int64",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Uncompressed,
            has_crc: false,
            write: || write::<Int64Type>("required int64 a", &int64_values(), properties()),
        },
        ColumnFixture {
            name: "int32_small_pages",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Uncompressed,
            has_crc: false,
            write: || {
                let properties = properties()
                    .set_write_batch_size(1024)
                    .set_data_page_row_count_limit(1024);
                write::<Int32Type>("required int32 a", &int32_values(), properties)
            },
        },
        ColumnFixture {
            name: "int32_snappy",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Snappy,
            has_crc: false,
            write: || {
                let properties = properties().set_compression(Compression::SNAPPY);
                write::<Int32Type>("required int32 a", &int32_run_values(), properties)
            },
        },
        ColumnFixture {
            name: "int32_snappy_random",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Snappy,
            has_crc: false,
            write: || {
                let properties = properties().set_compression(Compression::SNAPPY);
                write::<Int32Type>("required int32 a", &int32_values(), properties)
            },
        },
        ColumnFixture {
            name: "int32_zstd",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Zstd,
            has_crc: false,
            write: || {
                let properties =
                    properties().set_compression(Compression::ZSTD(ZstdLevel::default()));
                write::<Int32Type>("required int32 a", &int32_run_values(), properties)
            },
        },
        ColumnFixture {
            name: "int32_zstd_random",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Zstd,
            has_crc: false,
            write: || {
                let properties =
                    properties().set_compression(Compression::ZSTD(ZstdLevel::default()));
                write::<Int32Type>("required int32 a", &int32_values(), properties)
            },
        },
        ColumnFixture {
            name: "int32_lz4_raw",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Lz4Raw,
            has_crc: false,
            write: || {
                let properties = properties().set_compression(Compression::LZ4_RAW);
                write::<Int32Type>("required int32 a", &int32_run_values(), properties)
            },
        },
        ColumnFixture {
            name: "int32_lz4_raw_random",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Lz4Raw,
            has_crc: false,
            write: || {
                let properties = properties().set_compression(Compression::LZ4_RAW);
                write::<Int32Type>("required int32 a", &int32_values(), properties)
            },
        },
    ]
    .into_iter()
    .chain(crc_column_fixtures())
    .collect()
}

fn crc_column_fixtures() -> [ColumnFixture; 3] {
    [
        ColumnFixture {
            name: "int32_crc",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Uncompressed,
            has_crc: true,
            write: || {
                let raw = write::<Int32Type>("required int32 a", &int32_values(), properties());
                stamp_page_crcs(&raw)
            },
        },
        ColumnFixture {
            name: "int32_lz4_raw_crc",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Lz4Raw,
            has_crc: true,
            write: || {
                let properties = properties().set_compression(Compression::LZ4_RAW);
                let raw = write::<Int32Type>("required int32 a", &int32_run_values(), properties);
                stamp_page_crcs(&raw)
            },
        },
        ColumnFixture {
            name: "int32_zstd_crc",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Zstd,
            has_crc: true,
            write: || {
                let properties =
                    properties().set_compression(Compression::ZSTD(ZstdLevel::default()));
                let raw = write::<Int32Type>("required int32 a", &int32_run_values(), properties);
                stamp_page_crcs(&raw)
            },
        },
    ]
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
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    (0..count).map(move |_| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state ^ (state >> 29)).to_le_bytes()
    })
}

/// PLAIN, uncompressed, and without statistics, which no workload here reads.
fn properties() -> WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN)
        .set_compression(Compression::UNCOMPRESSED)
        .set_statistics_enabled(EnabledStatistics::None)
}

/// Writes `values` as one column declared as `column`, split evenly over
/// [`ROW_GROUP_COUNT`] row groups.
#[expect(
    clippy::expect_used,
    reason = "benchmark setup should panic on a fixture that cannot be written"
)]
fn write<T: DataType>(
    column: &str,
    values: &[T::T],
    properties: WriterPropertiesBuilder,
) -> Vec<u8> {
    let schema = Arc::new(
        parse_message_type(&format!("message m {{ {column}; }}"))
            .expect("the schema is well-formed"),
    );
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, Arc::new(properties.build()))
        .expect("the writer accepts the schema");
    for row_group_values in values.chunks(values.len().div_ceil(ROW_GROUP_COUNT)) {
        let mut row_group = writer.next_row_group().expect("a row group starts");
        let mut column_writer = row_group
            .next_column()
            .expect("the column starts")
            .expect("the schema has one column");
        column_writer
            .typed::<T>()
            .write_batch(row_group_values, None, None)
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
