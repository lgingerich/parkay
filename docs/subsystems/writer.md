# Writer subsystem (`src/thrift/writer.rs`, `src/encoding/`, `src/page/`, `src/metadata/`, `src/pruning/`, `src/writer/`)

> **Status: Design (2026-12-20, branch `feat/writer`).** Concrete architecture, layer placement, public APIs, encoding/statistics/layout contracts, and staged implementation plan for Step 11 of [`docs/design.md`](../design.md). Cost sketch and benchmark targets live in [`docs/perf/writer.md`](../perf/writer.md).

What this phase adds: a sans-I/O, engine-agnostic Parquet writer in `parkay` paired with zero-copy Apache Arrow (`parkay-arrow`) and DataFusion (`parkay-datafusion`) write paths. It shares the reader's four-layer DAG, safe-Rust invariant (`#![deny(unsafe_code)]`), `Send + Sync` ownership model, and pinned format target (`apache-parquet-format-2.14.0`, `format/parquet.thrift`).

---

## Architectural principles & layer placement

The writer extends `crates/parkay/src/` without breaking the strict four-layer acyclic DAG enforced by `xtask/src/layers.rs`:

```text
Layer 0 (vocabulary & errors)
  types.rs (+ to_code)  |  limits.rs  |  errors/ (+ writer.rs)
                               │
Layer 1 (format-agnostic primitives & wire protocol)
  primitives/ (+ varint write, bitpack pack)  |  thrift/ (+ writer.rs)  |  crypto/  |  variant/
                               │
Layer 2 (Parquet page framing & pure wire codecs/encodings)
  page/ (+ Compressors, PageHeader encode, V1/V2 body framing)
  encoding/ (+ pure wire encoders in existing isolated sibling modules)
                               │
Layer 3 (public sans-I/O subsystems — acyclic)
  metadata/ (+ SchemaBuilder, Footer/ColumnChunk/SchemaElement encoders)
  pruning/  (+ OffsetIndex/ColumnIndex encoders, BloomFilterBuilder)
  column/   (reader — unchanged)
  writer/   (new — ColumnWriter, FileWriter, Compressors re-export, stats, dictionary, selector)
```

### Layer DAG rule for `writer/` (`xtask/src/layers.rs`)

`writer/` sits beside `column/` in Layer 3 and is completely acyclic with it (`writer` never imports `column`, and `column` never imports `writer`):

```rust
Rule {
    unit: "writer",
    isolate_children: false,
    allow: &[&[
        "types::**",
        "limits::**",
        "errors::**",
        "primitives::**",
        "thrift::**",
        "crypto::**",
        "page::**",
        "encoding::**",
        "metadata::*",
        "pruning::*",
    ]],
    gated: &["simdutf8"],
}
```

### Sans-I/O concurrency and ownership model

Just as the reader separates `Metadata`, `ColumnReader`, and `Codecs` so callers control I/O and threading, the writer splits into three plain owned `Send + Sync` values with zero internal threads, locks, globals, or hidden I/O:

| Type | Scope | Owns | Role |
|---|---|---|---|
| `ColumnWriter` | One leaf column (reused across row groups and files) | Page staging slab, dictionary table, level encoder, stats accumulator, optional Bloom filter | Encodes batches of one column into compressed pages and yields a `FinishedChunk` |
| `Compressors` | One worker thread (shared across columns run sequentially) | Lazily initialized codec contexts (`CCtx`, `snap::raw::Encoder`, `libdeflater::Compressor`) + one shared compression scratch buffer | Compresses pages without per-column codec context or scratch duplication |
| `FileWriter` | One output Parquet file | File byte cursor, row-group metadata summaries, buffered page-index bytes | Emits leading `PAR1`, registers `FinishedChunk` byte ranges in column order, and emits the contiguous tail (`ColumnIndex`es + `OffsetIndex`es + `FileMetaData` + `len` + `PAR1`) |

**Why this split works for both sequential and parallel callers:**
- **Single-threaded streaming:** A caller owns one `Compressors` and one `ColumnWriter` per column, feeds batches across columns until a row-group row or byte threshold triggers, calls `finish_chunk(&mut compressors)` on each column in order, writes each chunk's bytes to its sink (`Write`, `AsyncWrite`, `ObjectStore`, `Vec<u8>`), hands the `FinishedChunk` metadata to `FileWriter`, and recycles the chunk byte buffer back into the next row group.
- **Parallel row-group encoding (`parkay-arrow` / `parkay-datafusion`):** A caller partitions a buffered row group's columns across worker tasks/threads, each with its own `ColumnWriter` and `Compressors`. Every column encodes, compresses, checksums, computes stats, and builds its Bloom filter independently with zero synchronization. Once done, chunks are written to the file sink in schema column order and registered with `FileWriter`.

### Physical file layout on disk

```text
+--------+---------------------------------------------+-------------------+
| "PAR1" | Row Group 0:                                | RG 0 Bloom        |
| (4 B)  |   Col 0: [DictPage?] [DataPage 0] [DP 1]... | Filters (opt.)    |
|        |   Col 1: [DictPage?] [DataPage 0] ...       | (per enabled col) |
+--------+---------------------------------------------+-------------------+
| Row Group 1: Col 0..N ...                            | RG 1 Bloom ...    |
+------------------------------------------------------+-------------------+
| Tail (contiguous for single-GET speculative tail reads):                 |
|   [All ColumnIndexes (RG 0..R, Col 0..C)]                                |
|   [All OffsetIndexes (RG 0..R, Col 0..C)]                                |
|   [FileMetaData Thrift] [footer_len: u32 LE] ["PAR1"]                    |
+--------------------------------------------------------------------------+
```

**Why Bloom filters sit per row group instead of inside the tail:**
- `parkay-arrow` and `parkay-datafusion` open files with a speculative 512 KiB tail fetch designed to capture `FileMetaData + OffsetIndex + ColumnIndex` in one object-store GET (`docs/subsystems/metadata.md`, Tier 9 `duckdb#27326`).
- Bloom filters can be multiple MiB per row group and are only read for columns whose predicates survive row-group statistics pruning. Placing Bloom filters immediately after their row group (and recording both `bloom_filter_offset` and `bloom_filter_length`) keeps the tail compact while still letting the writer discard each row group's Bloom filter memory as soon as that row group is flushed.

---

## Layer-by-layer design

### Layer 0: Vocabulary & Errors (`src/types.rs`, `src/errors/writer.rs`)

- **`src/types.rs`:** Add symmetric `pub(crate) const fn to_code(self) -> i32` methods on `PhysicalType`, `Repetition`, `EdgeInterpolationAlgorithm`, `CompressionCodec`, `Encoding`, `PageType`, and `BoundaryOrder`, with `const _: () = assert!(...)` round-trip proofs against `from_code` (matching the existing `ENCODINGS_ALL` compile-time proof). Add `Encodings::insert(&mut self, encoding: Encoding)` and `Encodings::iter(self)`.
- **`src/errors/writer.rs`:** Public Layer 0 error types re-exported from `errors` and `writer` (and `metadata` for schema building):
  - `SchemaBuildError`: invalid tree structure, empty root, duplicate/invalid field config, missing/zero `type_length` on `FIXED_LEN_BYTE_ARRAY`, `type_length` set on non-FLBA, invalid decimal precision/scale for the physical type, depth exceeding `SCHEMA_DEPTH_MAX` (256), definition or repetition level exceeding `u8::MAX`, invalid `LogicalType` for `PhysicalType`.
  - `WriteError`: input contract violations (`InputLengthMismatch`, `MissingValidity`, `UnexpectedValidity`, `MissingLevels`, `UnexpectedLevels`, `LevelOutOfRange`, `InvalidOffsets`, `InvalidView`, `InvalidUtf8`, `DecimalOutOfRange`, `DictionaryIndexOutOfRange`, `ColumnCountMismatch`, `RowCountMismatch`), codec/feature errors (`UnsupportedCodec`, `CompressionFailed`), format overflow (`PageTooLarge`, `FooterTooLarge`, `RowGroupTooLarge`, `OffsetOverflow`), and invalid state (`FileAlreadyFinished`, `ChunkNotStarted`).

### Layer 1: Primitives & Thrift Writer (`src/primitives/`, `src/thrift/writer.rs`)

1. **Varints (`src/primitives/varint.rs`):**
   - Promote `write_uleb128` (`u32`, `u64`) and `write_zigzag` (`i32`, `i64`) from `test_support` to `pub(crate)` with inline fast paths for 1- and 2-byte varints (covering almost all Thrift headers, field deltas, and RLE run headers) plus a fixed `[u8; 10]` stack encode helper for zero-reallocation writes into `&mut Vec<u8>`.
2. **Bit-packing (`src/primitives/bitpack/pack.rs`):**
   - Add LSB-first group packers mirroring `unpack`: `pack_groups_u8(src: &[u8], dst: &mut [u8], bit_width: u8)`, `pack_groups_u32(src: &[u32], dst: &mut [u8], bit_width: u8)`, and `pack_groups_u64(src: &[u64], dst: &mut [u8], bit_width: u8)` operating on multiples of 8 values, plus a single-group padded helper for tails.
   - **Scalar first, SIMD on evidence:** Implement clean fixed-width scalar shift-and-OR loops per bit width (with direct fast paths for `0, 1, 2, 4, 8, 16, 32, 64` so LLVM autovectorizes). Add explicit `fearless_simd` packing kernels only if `xtask profile` on writer benchmarks shows bit-packing is a real bottleneck.
3. **Thrift Compact Protocol Writer (`src/thrift/writer.rs`):**
   - Zero-allocation streaming `CompactWriter<'a>(&'a mut Vec<u8>)` with no intermediate AST and no recursion.
   - Struct scopes use a lightweight value type `StructWriter<'a, 'b>` holding `(writer: &'a mut CompactWriter<'b>, last_field_id: i16)`:
     - Writes compact delta headers `((delta as u8) << 4) | wire_type` when `1 <= delta <= 15`, else `wire_type` + zigzag `field_id`.
     - `bool` fields inline `BOOL_TRUE`/`BOOL_FALSE` directly in the field header; list elements write `1`/`0`.
     - Explicit `finish(self)` writes `wire_type::STOP` (with a `debug_assert!` in `Drop` if forgotten, or `write_struct(|s| ...)` closure helper so `STOP` can never be omitted!). The closure pattern `writer.write_struct(|s| { ... })` guarantees balanced `STOP` markers with zero runtime overhead and zero possibility of forgetting `finish()`.
     - Helpers: `field_bool`, `field_i8`, `field_i16`, `field_i32`, `field_i64`, `field_double`, `field_binary`, `field_str`, `field_list(elem_type, len, |w| ...)`, `field_struct(id, |s| ...)`.
   - Verified by differential round-trip `proptest` against `CompactReader` and against `thrift::test_support::encode`.

### Layer 2: Page Framing, Compression & Pure Wire Encoders (`src/page/`, `src/encoding/`)

#### Compression (`src/page/codec/`)
- **`Compressors`** (publicly re-exported from `writer`, parallel to `Codecs` from `column`):
  - Holds lazily initialized per-thread contexts plus a single shared scratch buffer (`Vec<u8>`) reused across all columns on that thread (Tier 9 `arrow-rs#12073`: avoids per-column compression buffer duplication).
  - Supported codecs (feature-gated identically to `Codecs`):
    - `Uncompressed`: zero copy.
    - `Snappy` (`snap::raw::Encoder`): one-shot `compress` into reused scratch.
    - `Zstd` (`zstd::zstd_safe::CCtx<'static>`): one-shot `compress2` with reused `CCtx` and configurable `ZstdLevel` (default level 3, range `-7..=22`; level set only when changed).
    - `Lz4Raw` (`lzzzz::lz4::compress`): one-shot into reused scratch, emitting canonical 1-byte `[0x00]` for empty payloads.
    - `Lz4` (Hadoop framing, legacy compat): chunked `[uncompressed_len BE][compressed_len BE][lz4 block]`.
    - `Gzip` (`libdeflater::Compressor`): single-member RFC 1952 gzip with configurable `GzipLevel` (default level 6, range `1..=12`, re-created only if level changes).
    - `Brotli` / `Lzo`: see **Sign-Off Items** below (`brotli-decompressor` is decompress-only; `lzokay` needs its `"compress"` feature enabled if LZO writing is desired).
- **`CompressionLevel`:** Explicit typed codec option (`Compression::Uncompressed`, `Compression::Snappy`, `Compression::Lz4Raw`, `Compression::Lz4`, `Compression::Gzip(GzipLevel)`, `Compression::Zstd(ZstdLevel)`, plus `Brotli` if enabled).

#### Page framing (`src/page/wire.rs`, `src/page/body.rs`)
- **`encode_page_header(&PageHeader, stats_bytes: Option<&[u8]>, out: &mut Vec<u8>)`:** Writes Thrift `PageHeader` for `DictionaryPage`, `DataPage` (V1), and `DataPageV2` directly into `out`.
  - Note on V1 vs V2 page statistics: when `ColumnIndex` is written (default), per-page `DataPageHeader.statistics` is **omitted** per the Parquet spec recommendation to avoid duplicating min/max bytes in both page headers and `ColumnIndex` (configurable for legacy readers that require page-header stats).
- **V1 page assembly:** `[rep_levels (4-byte len + RLE)?][def_levels (4-byte len + RLE)?][values]` → compress whole payload → optional CRC-32 (`crc32fast::hash`) over stored bytes → emit `PageHeader` + stored bytes.
- **V2 page assembly:** `[rep_levels (raw RLE, no 4-byte len)?][def_levels (raw RLE, no 4-byte len)?]` kept uncompressed in front; compress **only** `[values]` into `Compressors` scratch.
  - **Skip unshrunk V2 compression (Tier 9 `parquet-java#3344`, `arrow-rs#8257`):** When `compressed_values.len() >= uncompressed_values.len()` (or savings below a small threshold, e.g., `< 1%`), store the uncompressed values directly and set `DataPageHeaderV2.is_compressed = false` (`compressed_page_size == uncompressed_page_size`). Readers skip decompression completely on incompressible pages.
  - Optional CRC-32 (`crc32fast::hash`) over the full stored page body (`[rep_levels][def_levels][stored_values]`, matching the Parquet spec and `parkay`'s reader).
- **Encryption hook:** Same seam between body framing and header/body emission as the reader (`page/body.rs`), so Step 11f adds `ColumnEncryptor` without touching `encoding/` or `ColumnWriter` value loops.

#### Pure wire encoders (`src/encoding/`)
Each encoder lives alongside its decoder inside the existing isolated child modules of `src/encoding/` (zero Arrow knowledge, zero `simdutf8`, zero steady-state allocations):

1. **`encoding/rle/` (`RleEncoder`):**
   - Supports bit widths `0..=32` (levels `1..=8` and dictionary codes `0..=32`, plus 1-bit `RLE` `BOOLEAN`).
   - **Group-at-a-time encoding (Tier 9 `arrow-rs#12276`, `#12281`):** Buffers at most 8 values for run detection and **packs completed 8-value bit-packed groups immediately** into the output slice, backpatching only the 1- or 2-byte bit-packed run header when the run closes (at most 63 groups = 504 values per bit-packed run, keeping the header 1 byte!).
   - **Fast paths:**
     - `encode_all_equal(value, count)` (one RLE run — handles all-valid / all-null / constant-dict pages in O(1) time).
     - `encode_bitmap_1bit(bitmap, bit_offset, count)` (encodes Arrow validity bitmaps and `RLE` `BOOLEAN` directly in 64-bit words: `word == 0` / `word == u64::MAX` emit RLE runs; mixed words copy straight as 1-bit bit-packed groups with zero unpacking!).
     - `encode_u8_slice` (levels `2..=8` bit) and `encode_u32_slice` (dictionary indices).
   - Wire invariant: never emits a `0` run header (matching reader tolerance/strictness).
2. **`encoding/plain.rs`:**
   - Fixed-width: direct `extend_from_slice` copy.
   - `BOOLEAN`: shifted bit copy (`primitives/bitmap`) into page buffer.
   - `BYTE_ARRAY`: 4-byte LE length + payload bytes.
3. **`encoding/byte_stream_split.rs`:**
   - Blocked transpose (`BLOCK = 64` or `128` values on stack) for widths `2, 4, 8, 16` (LLVM auto-vectorizes cleanly) plus general runtime width `W`.
4. **`encoding/delta_binary_packed.rs`:**
   - **Native-width `DeltaEncoder32` (`i32`) and `DeltaEncoder64` (`i64`)** (Tier 9 `arrow-rs#12272`: avoids widening `i32` to `i64` for min/max & bit-width calculations, ~4× faster).
   - Default block size `128`, `4` miniblocks of `32` values (standard Parquet parameters).
   - Zero-width miniblock fast path when all 32 deltas equal `min_delta` (emits 0 packed bytes).
5. **`encoding/delta_length_byte_array.rs` & `encoding/delta_byte_array/`:**
   - Composes `DeltaEncoder32` (allowed by existing `ENCODING_DELTA_LENGTHS` layer rule in `xtask/src/layers.rs`!).
   - `DELTA_LENGTH_BYTE_ARRAY`: encodes lengths via `DeltaEncoder32`, then appends raw value bytes contiguously.
   - `DELTA_BYTE_ARRAY`: computes common prefix length against previous value (8-byte word XOR + `trailing_zeros() / 8` fast path), encodes prefix lengths + suffix lengths via two `DeltaEncoder32` streams, appends suffix bytes. Works for both `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY`.
6. **`encoding/alp.rs`:**
   - `FLOAT` and `DOUBLE` ALP encoder (`Encoding::Alp = 10`), matching `parkay`'s ALP decoder and `format/parquet.thrift`:
   - Samples candidate `(exponent, factor)` pairs from the page/chunk to pick the top combinations; encodes 1,024-value vectors with FOR (`min`) + `pack_groups_u32`/`u64` + exception value/position patching; falls back cleanly to raw vector mode when exception rate is too high.

---

### Layer 3: Schema Builder, Metadata & Pruning Encoders (`src/metadata/`, `src/pruning/`)

#### `SchemaBuilder` (`src/metadata/schema.rs`)
- Produces the exact same `metadata::Schema` type the reader uses, enabling zero-friction round-trip testing and schema reuse across files (`open(..., Some(&schema))`).
- Iterative builder API (no recursion; validates `depth_max <= SCHEMA_DEPTH_MAX` and `def_level`/`rep_level <= u8::MAX` at build time):
  - `SchemaBuilder::new(root_name)`
  - Leaf constructors: `add_leaf(LeafSpec)` (physical type, repetition, optional `LogicalType`, optional `type_length`, optional `field_id`, optional geospatial `crs`).
  - Group scoping: `begin_group(GroupSpec)` / `end_group()` (or `group(GroupSpec, |g| ...)` closure helper) for structs, lists (3-level standard Parquet `LIST` wrapper), and maps (`MAP` / `key_value`).
  - Validates all Parquet schema invariants up front (`FIXED_LEN_BYTE_ARRAY` `type_length > 0`, decimal precision/scale vs physical type width, non-empty group children, etc.) returning `Result<Schema, SchemaBuildError>`.
- **Dual `LogicalType` + `ConvertedType` emission (`metadata/wire/schema_element.rs`):**
  - Emits modern `LogicalType` (field 10) for every logical type, AND emits the legacy `ConvertedType` (field 6, plus `scale`/`precision` fields 7/8 for decimals) whenever an exact legacy equivalent exists (`UTF8`, `MAP`, `LIST`, `ENUM`, `DECIMAL`, `DATE`, `TIME_MILLIS`, `TIME_MICROS`, `TIMESTAMP_MILLIS`/`MICROS` when `adjusted_to_utc == true`, `INT_*`/`UINT_*`, `JSON`, `BSON`, `INTERVAL`), ensuring compatibility with older readers (Spark, Hive, Presto, legacy `parquet-cpp`).

#### Metadata encoders (`src/metadata/wire/`)
- Direct Thrift writers using `thrift::CompactWriter`:
  - `encode_schema_elements(&Schema, &mut CompactWriter)`
  - `encode_statistics(&EncodedStatistics, &mut CompactWriter)` (writes `null_count`, `distinct_count`, modern `min_value`/`max_value`, `is_min_value_exact`/`is_max_value_exact`; omits deprecated `min`/`max` unless `CompatibilityProfile::Legacy` requests them).
  - `encode_column_chunk(&FinishedChunkMeta, &mut CompactWriter)`: always emits `ColumnMetaData.encoding_stats` (field 13) so readers know all-dictionary chunks without reading page headers (Tier 9 `duckdb#24957`); emits `bloom_filter_offset` + `bloom_filter_length`, `size_statistics` (field 15, including `unencoded_byte_array_data_bytes` and optional level histograms), and `geospatial_statistics` (field 16) when present.
  - `encode_file_metadata(&FileMetaDataDraft, &mut CompactWriter)`: sets `version` (`1` for V1 profiles, `2` for V2 profiles), `schema`, `num_rows`, `row_groups`, `key_value_metadata`, `created_by` (e.g. `"parkay version 0.1.0"`), and **`column_orders`** (`TypeDefinedOrder` for every supported leaf column, matching `docs/subsystems/pruning.md` trust rules).

#### Page index & Bloom filter encoders (`src/pruning/`)
- **`encode_offset_index` (`pruning/offset_index.rs`):** Encodes `PageLocation`s `(offset, compressed_page_size, first_row_index)` and optional `unencoded_byte_array_data_bytes`.
- **`encode_column_index` (`pruning/column_index.rs`):** Encodes `1: null_pages`, `2: min_values`, `3: max_values`, `4: boundary_order` (`Ascending` / `Descending` / `Unordered` computed in one pass across non-null page bounds), `5: null_counts`, optional `6: repetition_level_histograms` / `7: definition_level_histograms`, and `8: nan_counts` (for `FLOAT`/`DOUBLE`/`FLOAT16`, matching `pruning/column_index.rs` 1:1 so `ColumnPruner` can prove `AllMatch` / `Exclude` when `nan_count == 0`).
- **`BloomFilterBuilder` (`pruning/bloom.rs`):**
  - Reuses the existing `SALT`, `BLOCK_SIZE = 32`, and `xxhash_rust::xxh64::xxh64` (seed 0).
  - **Sizing formula (Tier 9 `parquet-format#547`):** Uses the proven `parquet-cpp`/`arrow-rs` SBBF sizing formula (`num_bits = -8 * ndv / ln(1 - fpp^(1/8))`, rounded up to a power of two, clamped to `[32, max_bytes]`) rather than the inconsistent table in the spec markdown.
  - **Foldable Bloom filters (Tier 9 `duckdb#28038`, `arrow-rs#10966`):** When NDV is unknown up front, starts at `max_bytes` (a power of two, default 1 MiB) and tracks approximate inserted distincts; at chunk finish, folds adjacent block pairs (`block[i] = block[2 * i] | block[2 * i + 1]`) repeatedly until the target FPP (default `0.05`) is met for the actual NDV. Because Parquet SBBF maps `hash` via `((hash >> 32) * 2^k) >> 32 == (hash >> 32) >> (32 - k)`, halving `2^k` to `2^(k - 1)` shifts the block index right by 1 bit (`old_index >> 1`), so adjacent-pair folding is exact with zero false negatives.
  - **Dictionary fast path (Tier 9 `arrow-rs#10966`):** While a column remains dictionary-encoded, nothing is hashed per row into the Bloom filter; at `finish_chunk()`, the Bloom filter is sized to the exact dictionary cardinality and filled once from the dictionary entries! Only if dictionary fallback occurs are existing dictionary entries + subsequent plain values inserted.
  - **Canonical float zero hashing:** When inserting `FLOAT`/`DOUBLE`/`FLOAT16`, `-0.0` is canonicalized to `+0.0` (matching `pruning/bloom.rs` reader semantics so `-0.0` and `+0.0` never miss).

---

### Layer 3: Core Sans-I/O Writer (`src/writer/`)

#### Input API (`src/writer/input.rs`) — Zero-copy symmetry with `column::ColumnOutput`

Callers pass borrowed Arrow-layout byte slices directly to `ColumnWriter::write_batch`:

```rust
/// Borrowed validity or boolean bitmap with an arbitrary starting bit offset
/// (matching Arrow's `BooleanBuffer` / `NullBuffer` slicing without copying).
#[derive(Debug, Clone, Copy)]
pub struct BitSlice<'a> {
    bytes: &'a [u8],
    bit_offset: usize,
    len: usize,
}

/// Physical input layout for a batch of leaf values.
///
/// Mirrors `column::ValuesLayout` plus Arrow's 64-bit offsets, German 16-byte views,
/// narrow integer inputs, and pre-dictionary inputs so `parkay-arrow` passes Arrow
/// buffers straight through with zero intermediate copies.
#[derive(Debug, Clone, Copy)]
pub enum ValuesInput<'a> {
    /// Fixed-width little-endian values already in the column's physical width
    /// (`INT32`, `INT64`, `FLOAT`, `DOUBLE`, `FIXED_LEN_BYTE_ARRAY`, `INT96`).
    Fixed { values: &'a [u8], value_size: u32 },
    /// Narrow integer values (`INT8`/`UINT8`/`INT16`/`UINT16`) widened to `INT32` on the fly.
    NarrowInt { values: &'a [u8], width: NarrowIntInput },
    /// 16- or 32-byte little-endian Arrow decimals (`Decimal128` / `Decimal256`) converted
    /// to big-endian `FIXED_LEN_BYTE_ARRAY(type_length)` or `BYTE_ARRAY` on the fly.
    Decimal { values: &'a [u8], input_width: DecimalInputWidth },
    /// Packed LSB-first booleans (`BOOLEAN`).
    Bitmap(BitSlice<'a>),
    /// Variable-width `BYTE_ARRAY` with 32-bit LE offsets (`slot_count + 1` offsets).
    ByteArray32 { values: &'a [u8], offsets: &'a [u8] },
    /// Variable-width `BYTE_ARRAY` with 64-bit LE offsets (`slot_count + 1` offsets).
    ByteArray64 { values: &'a [u8], offsets: &'a [u8] },
    /// Variable-width `BYTE_ARRAY` in Arrow 16-byte German view layout (`Utf8View`/`BinaryView`).
    ByteView { views: &'a [u8], buffers: &'a [&'a [u8]] },
    /// Pre-dictionary encoded input (e.g. Arrow `DictionaryArray` or constant vector):
    /// inserts each referenced dictionary entry once rather than hashing every row.
    Dictionary {
        keys: &'a [u8],
        key_width: DictionaryKeyWidth,
        dictionary: &'a DictionaryValuesInput<'a>,
    },
}

/// One batch of rows for a single leaf column.
#[derive(Debug, Clone, Copy)]
pub struct ColumnInput<'a> {
    values: ValuesInput<'a>,
    /// Flat nullable validity (`None` if required or no nulls in this batch).
    validity: Option<BitSlice<'a>>,
    /// Nested definition levels (`definition_level_max > 1`, or any repeated column).
    definition_levels: Option<&'a [u8]>,
    /// Nested repetition levels (`repetition_level_max > 0`).
    repetition_levels: Option<&'a [u8]>,
    /// Number of top-level rows in this batch (equals `slot_count` for non-repeated columns).
    row_count: u32,
}
```

**Why `ValuesInput` is worth every enum arm:**
- `ByteView` avoids flattening DataFusion 56's default `Utf8View`/`BinaryView` batches into `StringArray` before writing, and lets the dictionary table hash inline `<= 12`-byte strings directly from the 16-byte view word!
- `Dictionary` gives the 2.4–4.5× Tier 9 speedup (`duckdb#27990`) when writing Arrow `DictionaryArray`s (such as preserved-dictionary reads piped straight back to a writer!).
- `NarrowInt` and `Decimal` mirror the reader's `Conversion` (`src/column/layout/convert.rs`), so `parkay-arrow` never allocates widened `i32` or byte-swapped decimal scratch arrays.
- All slice bounds and invariants are validated at the batch boundary once per `write_batch`, never inside per-value loops.

#### Dictionary encoder (`src/writer/dictionary.rs`)
- **Hash table:** `hashbrown::HashTable` + `foldhash::fast::FixedState` (already evaluated in [`docs/perf/dependencies.md`](../perf/dependencies.md)).
- **Entry layout:**
  - Fixed-width columns (`4`, `8`, `16` bytes, general `W`): store `(hash: u64, value: inline_or_slab_offset, dict_id: u32)` — storing the `u64` hash prevents rehashing on table growth (Tier 9 `arrow-rs#11524`).
  - Variable-width `BYTE_ARRAY`: store a 16-byte German-style view `(len: u32, prefix: [u8; 4], slab_idx: u32, offset: u32)` (or inline bytes when `len <= 12`) inside the entry alongside the `u64` hash, backed by 1 MiB slab buffers (Tier 9 `trino#32001`, `arrow-rs#10862`). Equality rejects almost all collisions in one `u64` prefix/len compare without touching the slab!
  - **Small direct-mapped adjacent-key cache** (e.g., 64-entry or 1-entry run/cache for `BYTE_ARRAY` / `Dictionary` inputs) accelerates sorted or clustered runs (Tier 9 `trino#30372`).
- **Dictionary budget & early abandonment:**
  - Hard cap: `dictionary_page_size_limit` (default **1 MiB** of PLAIN dictionary bytes).
  - **Early abandonment:** Check cardinality once after the first `4,096` non-null values (configurable): if `distinct_count > 3,072` (> 75% unique, and not a `Dictionary` input), abandon dictionary encoding immediately rather than hashing another 1 MiB of unique values only to discard them (addresses Tier 9 `arrow-rs#10775` / `#12291` cleanly without complex profit models).
  - On fallback (either early abandonment or hitting the 1 MiB dictionary cap):
    - Pages **already flushed** as `RLE_DICTIONARY` stay valid as-is (the dictionary page is still emitted at the start of the chunk); **only** the current buffered page and subsequent pages switch to the fallback encoding (matching Parquet's standard per-page dictionary fallback semantics).
    - If **zero** data pages have been flushed yet when early abandonment fires on the very first page, the dictionary is discarded cleanly and **no dictionary page is written at all**, so the chunk is 100% non-dictionary!

#### Encoding selection under a byte budget (`src/writer/selector.rs`, Step 11c)
- Configured by `EncodingPolicy`:
  - `EncodingPolicy::Auto` (default): selects the best encoding permitted by the active `CompatibilityProfile` within a bounded CPU/byte sampling budget.
  - `EncodingPolicy::Explicit(Encoding)`: forces a specific encoding (validated against the column's physical type at writer setup).
- **How `Auto` chooses honestly (Tier 9 `duckdb#25785`, `vortex#11721`):**
  1. For `BOOLEAN`: `RLE` (or `PLAIN` in profiles/pages where `RLE` expands).
  2. For dictionary-eligible types, dictionary encoding runs first (subject to early abandonment at 4,096 non-null values and the 1 MiB dictionary limit). If the chunk stays dictionary-encoded, `RLE_DICTIONARY` wins with zero extra sampling pass.
  3. When dictionary is disabled or abandoned, evaluate candidate non-dictionary encodings on a bounded sample of the **first 4,096 non-null values** (from the buffered first page, already L1/L2 cache-resident!) by **actually encoding the sample** into a reused scratch buffer and measuring exact encoded bytes (optionally compressed if codec is Snappy/LZ4/Zstd? Start with exact encoded byte size + simple entropy/byte-stream heuristic, then validate with benchmarks on ClickBench/TPC-H in `../columnar-bench`!):
     - `INT32` / `INT64`: `DELTA_BINARY_PACKED` vs `BYTE_STREAM_SPLIT` (only if profile enables) vs `PLAIN`.
     - `FLOAT` / `DOUBLE`: `ALP` (in `Compact` / ALP-enabled profiles) vs `BYTE_STREAM_SPLIT` vs `PLAIN`.
     - `BYTE_ARRAY`: `DELTA_BYTE_ARRAY` vs `DELTA_LENGTH_BYTE_ARRAY` vs `PLAIN`.
     - `FIXED_LEN_BYTE_ARRAY`: `BYTE_STREAM_SPLIT` vs `DELTA_BYTE_ARRAY` vs `PLAIN`.
  4. Require a clear margin (e.g., `candidate_bytes * 100 <= plain_bytes * 90`, ≥ 10% smaller than `PLAIN`) to beat `PLAIN`, so near-ties pick `PLAIN` for maximum reader speed.
  5. Lock the winning fallback encoding for the remainder of the row group (no per-page re-sampling overhead).

#### Statistics accumulator (`src/writer/stats.rs`, Step 11b)
Guarantees 100% compliance with `format/parquet.thrift` and every trust rule in [`docs/subsystems/pruning.md`](pruning.md):
- **Per-page and per-chunk stats in one pass** while values are cache-resident; copies `min`/`max` bytes for `BYTE_ARRAY` **only when a new extreme is found** (Tier 9 `arrow-rs#10745`).
- **Dictionary fast path (Tier 9 `arrow-rs#12282`):** When a page is dictionary-encoded, track which dictionary IDs appear in the page (or track min/max of newly inserted entries + per-page min/max) so chunk statistics scan the dictionary entries **once** at flush instead of comparing every row. For per-page `ColumnIndex` bounds on dictionary pages: keep a compact `min_code`/`max_code` or per-page bitset over dictionary IDs (for dictionaries ≤ 64K entries, a bitset is ≤ 8 KiB!) and compute page min/max over only the set bits at page flush!
- **Floating-point exactness (`FLOAT`, `DOUBLE`, `FLOAT16`):**
  - `NaN` values increment `nan_count` and are **never** written as `min_value` or `max_value`.
  - All-NaN pages have `is_null_page = false`, no `min_value`/`max_value`, and `nan_count == non_null_count`.
  - When `min_value == +0.0`, canonicalize to **`-0.0`**; when `max_value == -0.0`, canonicalize to **`+0.0`** (Parquet spec §Statistics).
  - Always emit `column_orders = TypeDefinedOrder` (or `Ieee754Total` only if configured; default `TypeDefinedOrder` for universal compatibility with DuckDB, Spark, DataFusion, and `arrow-rs`).
- **Unsigned & decimal ordering:**
  - `LogicalType::Integer { signed: false, .. }` compares as `u32`/`u64`.
  - `LogicalType::Decimal` compares as signed big-endian two's complement (fixed or variable length).
  - `BYTE_ARRAY` / `FIXED_LEN_BYTE_ARRAY` (other than decimals / `FLOAT16`) compares as unsigned lexicographic bytes.
  - `GEOMETRY` / `GEOGRAPHY`: omits standard byte `min_value`/`max_value` and computes `GeospatialStatistics::bbox` (`xmin, xmax, ymin, ymax`, optional `z`/`m`) from WKB payloads!
- **Statistics truncation (`statistics_truncate_length`, default 64 bytes):**
  - For `BYTE_ARRAY` / `FIXED_LEN_BYTE_ARRAY` (excluding `Decimal` and `Float16`), truncates `min_value` and `max_value` to `<= N` bytes:
    - `min_value`: take prefix (for `LogicalType::String`, back up to the last valid UTF-8 char boundary); sets `is_min_value_exact = false`.
    - `max_value`: take prefix (valid UTF-8 char boundary for `String`), increment the last byte (or last Unicode scalar value for `String`) so the truncated bound is a strict upper envelope; if unincrementable (all `0xFF` or max scalar values), omit `max_value`; sets `is_max_value_exact = false`.
  - Never truncates values already `<= N` bytes (`is_*_value_exact = true`).

#### Page & row-group sizing defaults & compatibility profiles (`src/writer/options.rs`)

| Parameter | Default | Rationale |
|---|---|---|
| `data_page_size_target` | `1 MiB` uncompressed | Cache-resident decompression; matches Parquet ecosystem standard |
| `data_page_row_count_limit` | `20_000` rows | Enables fine-grained `ColumnIndex` page pruning & fast point lookups (Tier 9 `arrow#15220`) |
| `dictionary_page_size_limit` | `1 MiB` | Bounds dictionary memory & read-time gather cache footprint |
| `row_group_row_count_max` | `1_048_576` rows | Balances compression ratio, parallelism, and pruning granularity |
| `row_group_size_target` | `128 MiB` uncompressed | Byte-accurate cap prevents multi-GB row groups on wide tables (Tier 9 `duckdb#25060`) |
| `write_checksums` | `true` | Hardware CRC-32 via `crc32fast` (~110 GiB/s, < 2% overhead on LZ4, ~0% on Zstd) |
| `write_page_index` | `true` | Contiguous `ColumnIndex` + `OffsetIndex` at tail for single-GET pruning |
| `statistics_truncate_length` | `Some(64)` | Caps footer/index bloat on long strings/blobs while preserving exactness flags |
| `bloom_filter` | Off by default (per-column opt-in, FPP `0.05`, max `1 MiB`) | Zero state/memory unless enabled (Tier 9 `arrow-rs#11149`) |

**Proposed `CompatibilityProfile` presets** (resolves the open question in `docs/design.md` — confirm with user before coding):

| Profile | Page Version | Default Codec | Allowed Encodings | Notes |
|---|---|---|---|---|
| `CompatibilityProfile::Portable` *(V1)* | `DataPageV1` (`version = 1`) | `Snappy` | `PLAIN`, `RLE_DICTIONARY` (or `PLAIN_DICTIONARY`), `RLE` (levels) | Maximum compatibility with legacy Hadoop/Hive/Impala/older Spark |
| `CompatibilityProfile::Modern` *(recommended default)* | `DataPageV2` (`version = 2`) | `Zstd(3)` | `PLAIN`, `RLE_DICTIONARY`, `RLE` (booleans & levels), `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, `BYTE_STREAM_SPLIT` | Supported by all modern engines (DataFusion, Arrow, DuckDB, Spark 3.5+, ClickHouse, Trino, Polars); unlocks V2 skip-unshrunk compression and zero-decompress level skips |
| `CompatibilityProfile::Compact` | `DataPageV2` (`version = 2`) | `Zstd(3)` | Everything in `Modern` + `ALP` (`FLOAT`/`DOUBLE`) | Maximum compression ratio for Parquet 2.14+ readers (Parkay, modern Arrow/DuckDB) |

Every profile setting (codec, level, page version, encoding policy, statistics, Bloom filter, dictionary cap) can be overridden globally or per column via `WriterOptions` / `ColumnWriterOptions` (resolved once per column at `ColumnWriter::begin`, never per batch — Tier 9 `arrow-rs#10880`).

#### Nested writer (Step 11d)
- `ColumnWriter` accepts `(definition_levels: &[u8], repetition_levels: &[u8], values: ValuesInput)` for any leaf column with `definition_level_max > 1` or `repetition_level_max > 0`.
- **Record-aligned V2 pages:** When a repeated column reaches `data_page_size_target` or `data_page_row_count_limit`, `ColumnWriter` flushes only at a record boundary (`rep_level == 0`) — unless a single giant record itself exceeds `Limits::page_size_max` (in which case it returns `WriteError::PageTooLarge` or splits cleanly in V1 mode). This guarantees exact `DataPageV2::num_rows` and exact `OffsetIndex::first_row_index` for every page.
- **Level generation in `parkay-arrow`:** An iterative walk over Arrow `StructArray`, `ListArray`, `LargeListArray`, `FixedSizeListArray`, and `MapArray` (depth bounded by `SCHEMA_DEPTH_MAX = 256`, matching the reader's `schema/` recursion bound in `ARCHITECTURE.md`), emitting `(def_levels, rep_levels)` in bounded chunks (e.g., 4,096–8,192 values at a time into reusable `Vec<u8>` buffers) straight into each leaf `ColumnWriter` without materializing levels for the whole row group.

#### Core sans-I/O usage sketch

```rust
let schema = SchemaBuilder::new("root")
    .add_leaf(LeafSpec::new("id", PhysicalType::Int64, Repetition::Required))
    .add_leaf(
        LeafSpec::new("name", PhysicalType::ByteArray, Repetition::Optional)
            .with_logical_type(LogicalType::String),
    )
    .build()?;

let options = WriterOptions::new(); // Modern profile by default
let mut file_writer = FileWriter::new(schema.clone(), options.clone())?;
sink.write_all(file_writer.magic_bytes())?; // "PAR1"

let mut compressors = Compressors::new();
let mut col_writers: Vec<ColumnWriter> = (0..schema.column_count())
    .map(|i| ColumnWriter::new(schema.column(i).unwrap(), &options))
    .collect::<Result<_, _>>()?;

// Per row group (columns may run sequentially or on separate threads):
for (col, batch_input) in col_writers.iter_mut().zip(&batch_inputs) {
    col.write_batch(*batch_input, &mut compressors)?;
}

let mut rg = file_writer.begin_row_group(row_count)?;
for col in &mut col_writers {
    let chunk = col.finish_chunk(&mut compressors)?;
    sink.write_all(chunk.page_bytes())?;
    rg.add_column_chunk(chunk.into_metadata())?; // records offsets & Bloom buffer
}
if let Some(bloom_bytes) = rg.finish_bloom_filters() {
    sink.write_all(&bloom_bytes)?;
}
rg.finish()?;

// End of file: contiguous [ColumnIndexes][OffsetIndexes][FileMetaData][len][PAR1]
let tail = file_writer.finish()?;
sink.write_all(&tail)?;
```

*(Note: `chunk.page_bytes()` can also be backed by a caller-owned `Vec<u8>` passed into `ColumnWriter::begin_chunk(&mut buf)` so page output buffers are reused across row groups with zero steady-state allocations!)*

---

## Arrow & DataFusion integrations (Step 11e)

### `crates/parkay-arrow/`
- **Schema conversion (`schema/write.rs`):**
  - `arrow_to_parquet_schema(&arrow_schema::Schema, &ArrowWriterOptions) -> Result<ParquetSchema, ArrowError>` covering all Arrow types: `Boolean`, `Int8..64`, `UInt8..64`, `Float16`/`Float32`/`Float64`, `Utf8`/`LargeUtf8`/`Utf8View`, `Binary`/`LargeBinary`/`BinaryView`, `FixedSizeBinary`, `Decimal128`/`Decimal256`, `Date32`/`Date64`, `Time32`/`Time64`, `Timestamp` (all units & UTC/local), `Duration`/`Interval`, `Null` (`UNKNOWN`), `Dictionary` (unwrapped to value type with dictionary encoding enabled), `Struct`, `List`/`LargeList`/`FixedSizeList`, `Map`, canonical extension types (`arrow.uuid`, `arrow.json`, `parquet.variant`, geospatial WKB).
  - Emits `"ARROW:schema"` key-value metadata (base64-encoded Arrow IPC schema message via `arrow-ipc`, already a workspace dependency!) by default, configurable via `ArrowWriterOptions::with_embed_arrow_schema(bool)`.
- **Three writer surfaces (mirroring the reader's three surfaces):**
  1. **`ArrowPushEncoder`** (sans-I/O, mirrors `ParquetPushDecoder`): caller pushes `RecordBatch`es and drains completed byte buffers (`Vec<u8>` / `Bytes`) whenever row groups flush or on `finish()`.
  2. **`ArrowWriter<W: std::io::Write>`** (synchronous, mirrors `ParquetRecordBatchReader`): wraps `ArrowPushEncoder` + `W`, buffers rows up to row-group row/byte limits, flushes row groups, and exposes `flush()` / `close() -> Result<FileMetaDataSummary, ArrowError>`.
  3. **`AsyncArrowWriter<W: AsyncWrite + Unpin + Send>`** (behind `async` feature, mirrors `ParquetRecordBatchStream`): drives `ArrowPushEncoder` with non-blocking writes and optional concurrent column encoding across row-group columns.
- **Zero-copy input dispatch:** Directly passes Arrow `ScalarBuffer`, `NullBuffer`, `OffsetBuffer`, `ByteView` buffers, and `DictionaryArray` keys/values into `parkay::writer::ValuesInput` without copying into intermediate buffers.

### `crates/parkay-datafusion/`
- Implement `FileFormat::create_writer_physical_exec` and `DataSink` (`ParkaySink`) on `ParkayFormat`:
  - Translates DataFusion 56's `TableParquetOptions` write fields (`compression`, `writer_version`, `dictionary_enabled`, `dictionary_page_size_limit`, `data_page_size_limit`, `data_page_row_count_limit`, `max_row_group_size`, `statistics_enabled`, `statistics_truncate_length`, `bloom_filter_on_write`, `bloom_filter_fpp`, `bloom_filter_ndv`, `allow_single_file_parallelism`, `maximum_parallel_row_group_writers`, `maximum_buffered_record_batches_per_stream`) into `ArrowWriterOptions`.
  - Streams output chunks directly to `object_store::ObjectStore::put_multipart` via `AsyncArrowWriter` / `ArrowPushEncoder`.

---

## Verification, differential oracles & fuzzing

1. **Dual-reader differential oracle (every increment):** Every file produced by `parkay` / `parkay-arrow` is read back and compared bit-for-bit by **both**:
   - `parkay` / `parkay-arrow` (self round-trip, including pruning & page index & Bloom filter probes), AND
   - `arrow-rs`'s `parquet` crate (independent reference reader, validating Thrift framing, CRCs, V1/V2 headers, encodings, statistics, `ColumnIndex`, `OffsetIndex`, `BloomFilter`, and `ARROW:schema`).
2. **Pruning soundness oracle (Step 11b):** Run `ColumnPruner` and `arrow-rs` pruning across every written file (including NaNs, `±0.0`, all-null pages, truncated UTF-8 strings, decimals, unsigned ints, and Bloom filter lookups) and assert zero false exclusions against a brute-force scan.
3. **Property-based tests (`proptest`):**
   - `CompactWriter` ↔ `CompactReader` round-trips across arbitrary nested structs, field deltas, varints, lists, and binaries.
   - `pack_groups_*` ↔ `unpack_groups_*` across every bit width `0..=64`.
   - Every encoding (`RLE`, `PLAIN`, `BYTE_STREAM_SPLIT`, `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, `ALP`) round-trips across edge-case distributions (empty, 1 value, all equal, extreme `MIN`/`MAX` wrapping deltas, NaN/±0.0/subnormals, empty strings, multi-KiB strings).
   - Bloom filter folding: folded filter has **zero false negatives** for every inserted value across all fold depths.
4. **Fuzzing:** Add `fuzz/fuzz_targets/writer_roundtrip_arrow_diff.rs` (arbitrary schema + row values + options → write with Parkay → verify `arrow-rs` and `parkay` read identical data).
5. **Benchmarks:** Add `crates/parkay/benches/writer.rs` and `crates/parkay-arrow/benches/arrow_write.rs` reporting throughput (MiB/s of input) and compressed file size vs. `arrow-rs` `parquet` and vs. raw copy/compression floors (see [`docs/perf/writer.md`](../perf/writer.md)).

---

## Staged implementation plan

Stacked on branch `feat/writer` in verified, benchmarked increments (`AGENTS.md` multi-increment rules):

| Step | Scope | Key deliverables |
|---|---|---|
| **11a** | **Foundation & first writer slice** | `types::to_code`, `primitives` varint write & scalar bit-packing, `thrift::CompactWriter`, `SchemaBuilder` + metadata encoders, `page/` `Compressors` & V1/V2 framing + CRC-32, `encoding/{plain,rle}` encoders, `writer/{options,input,dictionary,column,file}` (flat required & nullable, `PLAIN` & `RLE_DICTIONARY`, all physical types + narrow ints & decimals), dual-reader oracle tests, `benches/writer.rs` skeleton |
| **11b** | **Statistics, page indexes & Bloom filters** | `writer/stats.rs` (exact min/max/null/NaN/±0.0/truncation/dict-derived/geospatial bbox), `encoding_stats`, `column_orders`, contiguous tail `ColumnIndex` + `OffsetIndex` encoders, foldable `BloomFilterBuilder` (per-RG placement + dict fast path), pruning soundness oracle tests |
| **11c** | **Remaining encodings & byte-budgeted selection** | `BYTE_STREAM_SPLIT`, native-width `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, `RLE` `BOOLEAN`, `ALP`, V2 skip-unshrunk compression, `writer/selector.rs` sampling selector & `CompatibilityProfile` presets, throughput & size benchmarks vs `arrow-rs` |
| **11d** | **Nested writer** | `def_levels` / `rep_levels` streaming in `ColumnWriter`, record-aligned V2 page splits, repeated `OffsetIndex` row accounting, optional `SizeStatistics` level histograms, nested oracle tests |
| **11e** | **Arrow & DataFusion writers** | `parkay-arrow` (`arrow_to_parquet_schema`, `ARROW:schema`, `ArrowPushEncoder`, `ArrowWriter`, `AsyncArrowWriter`, zero-copy `ByteView`/`Dictionary`, optional parallel column encoding) + `parkay-datafusion` (`ParkaySink` / `create_writer_physical_exec`, `TableParquetOptions` write parity), `benches/arrow_write.rs` |
| **11f** | **Modular Encryption writer** *(optional follow-up)* | `crypto/` `FileEncryptionProperties` & `ColumnEncryptor` (`AES_GCM_V1`, `AES_GCM_CTR_V1`, signed `PAR1` & encrypted `PARE` footers) behind `encryption` feature |

---

## Open decisions & sign-off items (before Step 11a coding)

Per `AGENTS.md`, the following dependency and default-behavior decisions need user sign-off before implementation begins:

1. **Dependencies (`crates/parkay/Cargo.toml`):**
   - **Dictionary hashing (`hashbrown` + `foldhash`):** Already evaluated and chosen in [`docs/perf/dependencies.md`](../perf/dependencies.md), not yet added to `crates/parkay/Cargo.toml` because the reader needed no hash table. Approve adding `hashbrown` (with `default-features = false`) and `foldhash`?
   - **Brotli write support:** `crates/parkay/Cargo.toml` currently depends on `brotli-decompressor` (decompress-only). Options:
     - *(a) Recommended:* Keep `brotli-decompressor` for now and return `WriteError::UnsupportedCodec(Brotli)` (Brotli is very slow to write and rare in modern analytical Parquet compared to Zstd/LZ4/Snappy), or
     - *(b)* Replace `brotli-decompressor` with the `brotli` crate (which re-exports `brotli-decompressor` and adds the compressor) behind the `brotli` feature.
   - **LZO write support:** `lzokay` is already a dependency with `features = ["decompress"]` (and `"compress"` in `dev-dependencies`). Options:
     - *(a) Recommended:* Keep LZO read-only (`WriteError::UnsupportedCodec(Lzo)` — LZO is a legacy Hadoop codec no modern writer emits), or
     - *(b)* Enable `features = ["decompress", "compress", "alloc"]` on `lzokay`.
2. **Default `CompatibilityProfile`:**
   - Recommend **`CompatibilityProfile::Modern`** (`DataPageV2`, `Zstd(3)`, `RLE_DICTIONARY` + `DELTA_*` + `BYTE_STREAM_SPLIT`, CRC-32 + page index on, skip-unshrunk V2 compression), with `Portable` (`DataPageV1`, `Snappy`) and `Compact` (`Modern` + `ALP`) one call away. Confirm whether `Modern` should be default or if `Portable` (`V1` + `Snappy`/`Zstd`) is preferred as the default.
3. **Scope of initial branch (`feat/writer`):**
   - Should `feat/writer` cover Steps **11a → 11e** (core + Arrow + DataFusion) and leave **11f** (Encryption writer) as a follow-up, or include 11f on the same branch?
