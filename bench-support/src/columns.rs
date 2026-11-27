//! Files for the column-read benchmarks (`benches/column.rs`), written by arrow-rs in
//! memory when a benchmark starts.
//!
//! Each entry is one file with one column, shaped to bring out one cost of reading a
//! column chunk. Entries are added as the reader learns to read more: so far every one
//! is a required fixed-width column stored PLAIN, uncompressed or compressed with Snappy,
//! Zstd, or LZ4 raw, which is what `parkay::column` reads.

use std::sync::Arc;

use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::data_type::{DataType, Int32Type, Int64Type};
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
#[must_use]
pub fn column_fixtures() -> Vec<ColumnFixture> {
    vec![
        ColumnFixture {
            name: "int32",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Uncompressed,
            write: || write::<Int32Type>("required int32 a", &int32_values(), properties()),
        },
        ColumnFixture {
            name: "int64",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Uncompressed,
            write: || write::<Int64Type>("required int64 a", &int64_values(), properties()),
        },
        ColumnFixture {
            name: "int32_small_pages",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Uncompressed,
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
            write: || {
                let properties = properties().set_compression(Compression::SNAPPY);
                write::<Int32Type>("required int32 a", &int32_run_values(), properties)
            },
        },
        ColumnFixture {
            name: "int32_snappy_random",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Snappy,
            write: || {
                let properties = properties().set_compression(Compression::SNAPPY);
                write::<Int32Type>("required int32 a", &int32_values(), properties)
            },
        },
        ColumnFixture {
            name: "int32_zstd",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Zstd,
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
            write: || {
                let properties = properties().set_compression(Compression::LZ4_RAW);
                write::<Int32Type>("required int32 a", &int32_run_values(), properties)
            },
        },
        ColumnFixture {
            name: "int32_lz4_raw_random",
            values_size: VALUES_SIZE,
            codec: FixtureCodec::Lz4Raw,
            write: || {
                let properties = properties().set_compression(Compression::LZ4_RAW);
                write::<Int32Type>("required int32 a", &int32_values(), properties)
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
