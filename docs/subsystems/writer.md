# Writer subsystem & Common / Read / Write architecture

> **Status: Implemented (2026-12-20, branch `feat/writer`, Steps 11.0–11f complete).** Concrete architecture, explicit `common` / `read/` / `write/` module layout across all three workspace crates, layer rules, wire invariants, public sans-I/O APIs, encoding/statistics/Bloom/nested/encryption contracts, and staged implementation record for Step 11 of [`docs/design.md`](../design.md). Cost sketch and measured benchmarks live in [`docs/perf/writer.md`](../perf/writer.md).

What this phase adds:
1. A clean upfront **Common / Read / Write** module architecture across `parkay`, `parkay-arrow`, and `parkay-datafusion` (Step 11.0), mechanically enforced across all three crates by `xtask/src/layers.rs` so read-only and write-only subsystems never tangle and shared format logic lives in exactly one place.
2. A sans-I/O, engine-agnostic Parquet writer in `parkay::write` paired with zero-copy Apache Arrow (`parkay_arrow::write`) and DataFusion 56 (`parkay_datafusion::write`) write paths (Steps 11a–11f).

It preserves Parkay's strict acyclic layer DAG, safe-Rust invariant (`#![deny(unsafe_code)]` in `parkay` and `parkay-datafusion`; read-only `unchecked.rs` isolated inside `parkay-arrow::read`), `Send + Sync` ownership model, and pinned format target (`apache-parquet-format-2.14.0`, `format/parquet.thrift`).

---

## Common / Read / Write architecture & layer placement

### Workspace-wide module map

Every publishable crate separates **Common** (shared format vocabulary, wire codecs, schema, index structures), **Read** (read-only scanning, decoding, pruning), and **Write** (write-only encoding, statistics, file/sink assembly):

```text
crates/parkay/src/
├── COMMON (Layers 0–2 — shared by reader & writer; never imports `read` or `write`)
│   ├── Layer 0: types.rs, limits.rs, errors/
│   ├── Layer 1: primitives/   # varint (R+W), bitpack (unpack+pack), bitmap, float16, spread, bytes
│   │            thrift/       # CompactReader + CompactWriter, shared wire/types/errors
│   │            crypto/       # AAD, AesKey, CipherMode, FileDecryption/FileEncryptionProperties, ColumnDecryptor/Encryptor
│   │            variant/      # Variant v1 decode + encode (already bidirectional)
│   └── Layer 2: schema/       # Schema, Node, SchemaBuilder, SchemaElement wire decode+encode
│                order.rs      # Canonical Parquet value ordering (ValueOrder & comparators)
│                convert.rs    # Pure leaf physical <-> Arrow byte conversions (Decimal, INT96, NarrowInt)
│                page/         # PageHeader (decode+encode), V1/V2 framing, CRC-32, codec/ (Decompress+Compress)
│                encoding/     # Pure wire decode+encode per encoding (isolated sibling modules)
│                index/        # OffsetIndex, ColumnIndex, BloomFilter (SBBF math, decode+encode)
│
├── READ (Layer 3 — read-only; never imports `write`)
│   └── read/
│       ├── mod.rs             # Re-exports `metadata`, `pruning`, `column`
│       ├── metadata/          # Lazy Metadata, open(), extract(), ChunkFacts, Request, templates
│       ├── pruning/           # Predicate, Value, ColumnPruner, trust.rs, PruneResult
│       └── column/            # ColumnReader, Chunk, ColumnOutput, selection, filter, Codecs
│
└── WRITE (Layer 3 — write-only; never imports `read`)
    └── write/
        ├── mod.rs             # Public writer API surface & `Compressors` re-export
        ├── options.rs         # WriterOptions, ColumnWriterOptions, CompatibilityProfile, EncodingPolicy
        ├── input.rs           # ColumnInput, ValuesInput, ValidityInput, BitSlice, DictionaryValuesInput
        ├── stats/             # mod.rs, geospatial.rs, truncate.rs: page/chunk stats, UTF-8/binary truncation, WKB bbox
        ├── dictionary.rs      # Hash table, geometric slabs, adjacent cache, two-stage abandonment
        ├── selector.rs        # Dual-bounded compressed/uncompressed sampling selector
        ├── levels.rs          # Dremel (rep, def) validation, record-boundary tracking, histograms
        ├── column/            # mod.rs, flat.rs, nested.rs, flush.rs: ColumnWriter, ChunkBuffer, FinishedChunk
        └── file.rs            # FileWriter, RowGroupWriter, FileMetaData/tail Thrift encoders

crates/parkay-arrow/src/
├── COMMON: schema/ (mod.rs, ipc.rs decoupled from Metadata, write.rs arrow_to_parquet_schema, geoarrow.rs),
│           error.rs, variant.rs
├── READ:   read/ (schema/ ArrowSchemaPlan/merge/parquet/Projection/DictionaryPolicy, unchecked.rs,
│                  reader/, async_reader/, decoder/, filter/, array/, selection.rs, metrics.rs)
└── WRITE:  write/ (writer.rs, async_writer.rs AsyncFileWriter, push.rs ArrowPushEncoder,
                    array.rs Arrow-to-ColumnInput + depth-bounded Dremel extraction, metrics.rs)

crates/parkay-datafusion/src/
├── COMMON:       options.rs (read + write TableParquetOptions, column_specific_options, kv metadata)
├── READ:         read/ (source.rs, reader.rs, morsel.rs, projection.rs, pruning.rs, filter.rs,
│                        coercion.rs, access_plan.rs, virtual_column.rs, stats.rs, metrics.rs)
├── WRITE:        write/ (sink.rs ParkaySink, writer.rs pipelined ObjectStoreWriter)
└── ORCHESTRATOR: format.rs (ParkayFormat/Factory -> read + write), table.rs
```

### Enforced DAG rules (`xtask/src/layers.rs`)

`xtask/src/layers.rs` is generalized in Step 11.0 to check per-crate rule tables for **`parkay`**, **`parkay-arrow`**, and **`parkay-datafusion`**, mechanically enforcing:
1. **Common never imports `read::*` or `write::*`.**
2. **`read::*` never imports `write::*`** (and inside `parkay::read`, `read::metadata -> read::pruning -> read::column` stays strictly acyclic; `parkay-arrow`'s sole `#![expect(unsafe_code)]` module `read/unchecked.rs` is unreachable from `write/`).
3. **`write::*` never imports `read::*`.**
4. **Top-level orchestrators (`parkay-datafusion::{format, table}`)** are the only modules permitted to wire `read` and `write` together.

In `crates/parkay/src/`:
- **Layer 2 Common rules:**
  - `schema`: allows `types`, `limits`, `errors`, `primitives`, `thrift` (no `simdutf8`).
  - `order`: allows `types`, `errors`, `primitives`.
  - `convert`: allows `types`, `errors`, `primitives`.
  - `index`: allows `types`, `limits`, `errors`, `primitives`, `thrift`, `crypto`, `order`.
  - `page`: allows `types`, `limits`, `errors`, `thrift`, `crypto`.
  - `encoding`: isolated children; allows `types`, encoding errors, `primitives`, `encoding::*` (plus `encoding::delta_binary_packed` for `delta_length_byte_array` and `delta_byte_array`).
- **Layer 3 Read rules:**
  - `read` (`src/read/mod.rs`): explicit rule allowing `read::**` (required so `layers.rs` accepts the parent re-export module).
  - `read::metadata`: allows Layers 0–1 + `schema::*` + `index::*` (no `simdutf8`).
  - `read::pruning`: allows Layers 0–1 + `schema::*` + `order::**` + `index::*` + `read::metadata::*`.
  - `read::column`: allows Layers 0–2 (`schema::*`, `order::**`, `convert::**`, `page::**`, `encoding::**`, `index::*`) + `read::metadata::*` + `read::pruning::*` (gated: `simdutf8`).
- **Layer 3 Write rule:**
  - `write`: allows Layers 0–2 (`schema::*`, `order::**`, `convert::**`, `page::**`, `encoding::**`, `index::*`) (gated: `simdutf8`).

**Public crate root (`crates/parkay/src/lib.rs`):** Pre-1.0 breaking path cleanup per `AGENTS.md`—expose one canonical surface (`parkay::{schema, index, variant, crypto, errors, types, read, write, Limits}`) with no duplicate legacy aliases.

### Step 11.0 extraction checklist (clean promotion to Layer 2 Common)

- **`schema/`:** Move `metadata/schema.rs` + `metadata/wire/schema_element.rs` + the thin Thrift/u32 decode helpers they need from `metadata/utils.rs` into `schema/`. Re-export `pub(crate) use wire::schema_decode` at `schema/mod.rs` and widen `Schema::{set_footer_prefix, footer_prefix, depth_max}` to `pub(crate)`.
- **`order.rs`:** Extract `ValueOrder`, `resolve_type_defined_order`, `resolve_deprecated_order`, and pure byte/float/decimal/`Float16`/`INT96` comparators out of `pruning/{trust,stats}.rs` into Layer 2 `order.rs`.
- **`convert.rs`:** Extract pure leaf byte-conversion helpers (`int96 <-> nanos`, `Decimal128/256 <-> big-endian bytes`, `NarrowInt <-> INT32`) out of `column/layout/convert.rs` (~150 LOC) into Layer 2 `convert.rs`.
- **`index/`:** Move `pruning/{offset_index,column_index,bloom}.rs` plus the shared `bounded_list_reserve`, `check_page_index_size`, `decode_non_negative_i64_list`, and `INITIAL_LIST_RESERVE_MAX` helpers from `pruning/mod.rs` into `index/`. Promote `ColumnIndex::{all_pages_nan_free, has_null_pages}` to `pub`.

### Six shared pieces guaranteed to live in one place

| Shared logic | Single home | Why sharing prevents bugs |
|---|---|---|
| Schema tree & `u8` level geometry | `schema/` | Reader and writer share `Schema`, `Node`, `definition_level_max`, `repetition_level_max`, and `SchemaElement` wire format |
| Canonical Parquet value ordering | `order.rs` | Writer `Statistics` / `BoundaryOrder` and reader `ColumnPruner` execute the exact same float/NaN/±0.0, unsigned int, big-endian decimal, `Float16`, `INT96`, and byte comparisons |
| Physical ↔ Arrow leaf conversion math | `convert.rs` | Decimal128/256 ↔ big-endian bytes, `NarrowInt` ↔ `INT32`, `INT96` ↔ nanos tested as direct round-trip pairs |
| Wire structs & Thrift field IDs | `thrift/`, `page/wire.rs`, `schema/`, `index/` | Decode and encode sit beside the same field IDs and enum codes so wire layout never drifts |
| SBBF Bloom filter core | `index/bloom.rs` | `SALT`, `BLOCK_SIZE = 32`, `xxh64(bytes, 0)`, and `((h >> 32) * blocks) >> 32` shared directly between `BloomFilter` probe and `BloomFilterBuilder` insert/fold |
| Codec framing helpers | `page/codec/` | Hadoop block framing, LZ4 empty block `[0x00]`, and RFC 1952 gzip rules stay in one place while `Codecs` (decompress state) and `Compressors` (compress state) stay separate |

---

## Sans-I/O concurrency, buffer ownership, and file layout

### Three plain owned `Send + Sync` values (zero threads, zero hidden I/O)

| Type | Scope | Owns | Role |
|---|---|---|---|
| `ColumnWriter` | One leaf column (reused across row groups & files) | Open page staging, dictionary table, level encoder, stats accumulator, optional Bloom filter | Encodes batches of one column into a caller-supplied `ChunkBuffer`, yielding `FinishedChunk` |
| `Compressors` | One worker thread (shared across columns run sequentially) | Lazily initialized codec contexts + **two** shared scratch buffers (`page_scratch` + `compress_scratch`) | Assembles & compresses pages without per-column codec context or scratch duplication |
| `FileWriter` | One output Parquet file | File byte cursor, row-group metadata summaries, single flat tail page-index `Vec<u8>` | Emits leading `PAR1`, registers `FinishedChunkMeta` offsets in column order, emits Bloom filters atomically per RG, and emits the contiguous tail |

### Zero-copy owned `ChunkBuffer` handoff (no dictionary `memcpy`, no borrow lifetimes)

On disk, Parquet requires `[DictPage][DataPage 0][DataPage 1]...` (`dictionary_page_offset < data_page_offset`), yet data pages flush incrementally during `write_batch` while the `DictionaryPage` is finalized only at `finish_chunk()` (or fallback).

- **`ChunkBuffer`:** Owned reusable container holding two separate buffers: `{ dictionary_page: Vec<u8>, data_pages: Vec<u8> }`.
- **Lifecycle:**
  1. Caller passes an owned `ChunkBuffer` into `ColumnWriter::begin_chunk(&mut self, buf: ChunkBuffer)` (which clears lengths while keeping capacities). `ColumnWriter` holds no borrow lifetimes and stays `Send + Sync`.
  2. `write_batch` appends flushed compressed data pages into `buf.data_pages` and records `OffsetIndex` page positions **relative to the start of `data_pages`**.
  3. `finish_chunk(&mut self, compressors: &mut Compressors) -> Result<FinishedChunk, WriteError>` writes the final `DictionaryPage` (if any) into `buf.dictionary_page`, leaving `buf.data_pages` untouched—**zero full-chunk `memcpy`**.
  4. `FinishedChunk` exposes `dictionary_page_bytes(&self) -> Option<&[u8]>` and `data_page_bytes(&self) -> &[u8]` (in exact on-disk order), plus `into_parts(self) -> (FinishedChunkMeta, ChunkBuffer)`.
  5. Caller writes `dictionary_page_bytes` then `data_page_bytes` to its sink, passes `FinishedChunkMeta` to `RowGroupWriter::add_column_chunk(...)` (which validates `column_index` order and shifts all `OffsetIndex` page positions by `chunk_file_offset + dict_page_len`), and recycles `ChunkBuffer` back into the next row group (or worker pool).
- **Error recovery:** If `write_batch` returns `Err`, `ColumnWriter` transitions to an error/idle state (so a stray `finish_chunk()` fails cleanly with `WriteError::ChunkNotStarted` rather than emitting corrupt data) and returns the reclaimed `ChunkBuffer` via `abort_chunk(&mut self) -> Option<ChunkBuffer>` (preserving capacities across resets).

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
- Speculative 512 KiB tail fetches (`parkay-arrow` / `parkay-datafusion`) are designed to capture `FileMetaData + OffsetIndex + ColumnIndex` in one object-store GET.
- Multi-MiB Bloom filters would evict page indexes from the tail read and are only read for columns surviving statistics pruning. Placing them immediately after each row group keeps the tail compact and lets the writer free each row group's Bloom filter memory immediately on flush.
- **Empty files (`0` rows):** Valid (`PAR1` + `FileMetaData { num_rows: 0, row_groups: [] }` + `footer_len` + `PAR1`). `FileWriter::begin_row_group(0)` returns `Err(WriteError::EmptyRowGroup)` so degenerate 0-row row groups are never emitted.

---

## Layer-by-layer design & wire invariants

### Layer 0: Vocabulary & Errors (`src/types.rs`, `src/errors/writer.rs`)

- **`src/types.rs`:** Add `pub(crate) const fn to_code(self) -> i32` on `PhysicalType`, `Repetition`, `EdgeInterpolationAlgorithm`, `CompressionCodec`, `Encoding`, `PageType`, and `BoundaryOrder`, with `const _: () = assert!(...)` round-trip proofs against `from_code`. Add `Encodings::insert(&mut self, encoding: Encoding)` and `Encodings::iter(self)`.
- **`src/errors/writer.rs`:** Public Layer 0 error types re-exported from `errors`, `write`, and `schema`:
  - `SchemaBuildError`: empty root / empty group, duplicate sibling field names (if disallowed), invalid repetition/physical/logical combination, missing/zero `type_length` on `FIXED_LEN_BYTE_ARRAY`, `type_length` set on non-FLBA, invalid decimal `precision`/`scale` for physical type, depth `> u8::MAX` (`255`) or exceeding `Limits::schema_depth_max`, definition/repetition level `> u8::MAX`.
  - `WriteError`: input contract errors (`InputLengthMismatch`, `MissingValidity`, `UnexpectedValidity`, `MissingLevels`, `UnexpectedLevels`, `LevelOutOfRange`, `InvalidLevels`, `InvalidOffsets`, `InvalidView`, `InvalidUtf8`, `DecimalOutOfRange`, `DictionaryIndexOutOfRange`, `ColumnCountMismatch`, `ColumnOrderMismatch`, `RowCountMismatch`, `EmptyRowGroup`), codec/feature errors (`UnsupportedCodec`, `CompressionFailed`, `InvalidOption`), format wire-limit overflows (`PageTooLarge`, `FooterTooLarge`, `RowGroupTooLarge`, `OffsetOverflow`), and lifecycle errors (`ChunkNotStarted`, `ChunkAlreadyStarted`). (`FileWriter::finish(self)` consumes `self` by value, making double-finish unrepresentable at compile time.)

### Layer 1: Primitives & Thrift Writer (`src/primitives/`, `src/thrift/writer.rs`)

1. **Varints (`src/primitives/varint.rs`):** Promote `write_uleb128` (`u32`, `u64`) and `write_zigzag` (`i32`, `i64`) to `pub(crate)` with inline 1- and 2-byte fast paths and a `[u8; 10]` stack encoder.
2. **Bit-packing (`src/primitives/bitpack/pack.rs`):** LSB-first group packers mirroring `unpack`: `pack_groups_u8`, `pack_groups_u32`, `pack_groups_u64` (multiples of 8 values, direct fast paths for `0, 1, 2, 4, 8, 16, 32, 64`), plus a single-group padded tail helper. Scalar first; add `fearless_simd` packing only if `xtask profile` proves it closes a real gap.
3. **Thrift Compact Protocol Writer (`src/thrift/writer.rs`):**
   - Zero-allocation streaming `CompactWriter<'a>(&'a mut Vec<u8>)` with no intermediate AST and no recursion.
   - Closure-scoped `writer.write_struct(|s| ...)` passes `StructWriter` (`last_field_id: i16`) and unconditionally appends `wire_type::STOP` on exit so `STOP` can never be forgotten.
   - **Exact Thrift Compact Protocol rules:**
     - Field header: `((delta as u8) << 4) | wire_type` when `1 <= delta <= 15`, else `wire_type` + zigzag `field_id`.
     - Struct `bool` fields inline `BOOL_TRUE (1)` / `BOOL_FALSE (2)` directly in the field header.
     - **`list<bool>` elements** (e.g., `ColumnIndex.null_pages`): list header uses element type `2` (`BOOL_FALSE`, matching Apache Thrift & `arrow-rs`), and each element byte is **`1` (`BOOL_TRUE`) or `2` (`BOOL_FALSE`)** (never `0`).
     - List/binary lengths validated `<= i32::MAX` (`WriteError::PageTooLarge` / `FooterTooLarge`).
   - Verified by `proptest` round-trips against `CompactReader` and `thrift::test_support::encode`.

### Layer 2: Shared Schema, Ordering, Conversions, Page Framing, Encodings & Indexes

#### Compression (`src/page/codec/`)
- **`Compressors`** (re-exported from `write`, parallel to `Codecs` in `read::column`):
  - Holds lazily initialized codec contexts plus **two** monotonic high-water scratch buffers (`page_scratch: Vec<u8>`, `compress_scratch: Vec<u8>`), **never zero-filled per page** (only grown with `resize` when a larger bound is needed).
  - Supported codecs (feature-gated identically to `Codecs`):
    - `Uncompressed`: zero copy.
    - `Snappy`: `Option<Box<snap::raw::Encoder>>` (lazy, avoiding 32 KiB table allocation for Zstd/LZ4 users).
    - `Zstd`: `Option<zstd::zstd_safe::CCtx<'static>>`, configurable `ZstdLevel` (`-7..=22`, default `3`). Resets with `ResetDirective::SessionOnly` on error, and `SessionAndParameters` when dropping from a high compression level so large internal tables aren't pinned forever.
    - `Lz4Raw`: `lzzzz::lz4::compress` into `compress_scratch`, guarding `src.len() <= LZ4_MAX_INPUT_SIZE` (`0x7E00_0000`) against `c_int` truncation; empty payload emits canonical 1-byte `[0x00]`.
    - `Lz4` (Hadoop framing, legacy compat): single-chunk framing per page when `len <= LZ4_MAX_INPUT_SIZE` (`[uncompressed_len BE][compressed_len BE][lz4 block]`), `[0, 0, 0, 0]` for empty payload.
    - `Gzip`: small cache (up to 4 `(CompressionLvl, libdeflater::Compressor)` slots) so mixed-level columns on one thread don't thrash C-heap allocations; default level `6` (`1..=12`).
    - `Brotli`: pure-Rust `brotli` crate (re-exporting `brotli-decompressor`) behind the `brotli` feature, configurable `BrotliLevel` (`0..=11`, default `1`).
    - `Lzo`: pure-Rust `lzokay` with `features = ["decompress", "compress", "alloc"]` behind the `lzo` feature (Hadoop block framing matching `page/codec/lzo.rs`).
- **All 8 Parquet codecs supported symmetrically** on both read and write (`Uncompressed`, `Snappy`, `Gzip`, `Lzo`, `Brotli`, `Lz4`, `Zstd`, `Lz4Raw`).

#### Page framing & wire accounting (`src/page/wire.rs`, `src/page/body.rs`)

| Field | Includes `PageHeader` bytes? | Wire type & invariant |
|---|---|---|
| `PageHeader.uncompressed_page_size` | **No** | `i32` (`<= Limits::page_size_max`). V2 includes uncompressed `[rep][def]` levels + uncompressed values |
| `PageHeader.compressed_page_size` | **No** | `i32` (`<= i32::MAX`). V2 includes uncompressed `[rep][def]` levels + stored values |
| `PageHeader.crc` (field 4) | **No** (hashes stored page body only) | `optional i32` via `crc32fast::hash(stored_body).cast_signed()` |
| `ColumnMetaData.total_uncompressed_size` | **Yes** (dict + all data page headers) | `i64` (`checked_add`) |
| `ColumnMetaData.total_compressed_size` | **Yes** (dict + all data page headers) | `i64` (`checked_add`) |
| `OffsetIndex::PageLocation.compressed_page_size` | **Yes** (`header_len + compressed_page_size`) | `i32` (**must check `header_len + compressed_page_size <= i32::MAX`!**) |
| `BloomFilterHeader.numBytes` | **No** | `i32` (power of 2 in `32..=1_073_741_824`) |
| `ColumnMetaData.bloom_filter_length` | **Yes** (`header_len + numBytes`) | `i32` |
| `RowGroup.total_byte_size` / `total_compressed_size` | **Yes** (sum of column chunks; excludes Bloom filters) | `i64` |
| `RowGroup.ordinal` | — | `optional i16`: set for `0..=32_767`; omitted for unencrypted files past 32,767 (error if encrypted) |

- **V1 framing:** `[rep (4B len + RLE)?][def (4B len + RLE)?][values]` → compress whole payload → optional CRC-32 → `PageHeader` + stored bytes. `DataPageHeader.{definition,repetition}_level_encoding` are `required` and always emit `Encoding::Rle` even when `def_max == 0` / `rep_max == 0`.
- **V2 framing:** `[rep (raw RLE)?][def (raw RLE)?]` kept uncompressed in front; `definition_levels_byte_length` / `repetition_levels_byte_length` are `0` whenever `def_max == 0` / `rep_max == 0`. Compress only `[values]`.
  - **Explicit `is_compressed`:** Always emit `DataPageHeaderV2.is_compressed = false` (field 7) when `codec == Uncompressed` OR compression is skipped (omitting field 7 defaults to `true` in Thrift). When `is_compressed == false` on an empty values section (e.g., all-null page), store **0 bytes** so `compressed_page_size == uncompressed_page_size`.
  - **V2 skip-unshrunk + incompressible circuit breaker:** Skip calling the compressor when `values.len() < 64` B. When `compressed.len() >= uncompressed.len() * 99 / 100`, discard compressed bytes and emit `is_compressed = false`. After **2** consecutive unshrunk pages (`values.len() >= 16 KiB`), back off compressing for `4 → 8 → 16 → 32` pages before re-probing 1 page (resetting to 0 if any probe shrinks), saving 10–30× CPU on incompressible columns.
- **Page statistics omission:** When `ColumnIndex` is emitted, omit `DataPageHeader.statistics` (per spec recommendation) to avoid duplicating min/max bytes.
- **Encryption seam:** Reserved between body framing and header/body emission in `page/body.rs` (Step 11f).

#### Pure wire encoders (`src/encoding/`)
Isolated sibling modules with zero Arrow knowledge, zero `simdutf8`, and zero steady-state allocations:

1. **`encoding/rle/` (`RleEncoder`):**
   - Bit widths `0..=32`:
     - **`bit_width == 0`** (1-entry dictionary): emit `[0x00]` (bit width) + single RLE repeated run `(count << 1)` with **0 value bytes** (never a bit-packed run).
     - **Group-at-a-time encoding (`1..=32` bit):** Buffers at most 8 values for run detection and packs completed 8-value bit-packed groups immediately, backpatching a 1-byte header (`groups <= 63`). Never emits a `0` run header.
     - **1-bit bitmap fast path (`encode_bitmap_1bit`):**
       - Processes 64-bit words directly (`0` / `u64::MAX` -> RLE runs; mixed -> raw 1-bit bit-packed groups), flushing bit-packed runs at **56 groups (7 × `u64` words)** so `(56 << 1) | 1 = 113 < 128` never overflows the 1-byte varint header.
       - Handles arbitrary `bit_offset & 7 != 0` via 9-byte shifted loads (matching `encoding/rle/bit.rs`), carries `(pending_bits: u8, pending_count: u8)` across multi-batch calls (zero-padding only in `finish()`), and masks dirty tail bits above `rem`.
     - **`RLE` `BOOLEAN` framing:** Always writes the **4-byte LE byte-length prefix** `[rle_byte_len: u32 LE][rle_stream]` in **both V1 and V2 pages** (matching `rle_boolean.rs`).
2. **`encoding/plain.rs`:** Fixed-width `extend_from_slice`; `BOOLEAN` shifted bit copy; `BYTE_ARRAY` `[len: u32 LE][bytes]`.
3. **`encoding/byte_stream_split.rs`:** 4×4 and 8×8 register-blocked byte-matrix transposes for widths `4` and `8`, blocked stack transposes (`BLOCK = 64`) for widths `2` and `16`, and general `W`.
4. **`encoding/delta_binary_packed.rs`:**
   - Native-width `INT32` and `INT64` encoders with `block_size = 128`, `miniblocks_per_block = 4` (32 values/miniblock), single-pass relative-delta block computation, and zero-fill-free stack miniblock bit-packing (`pack_miniblock_u32`/`pack_miniblock_u64`).
   - Wrapping delta arithmetic: `delta = val[i].wrapping_sub(val[i - 1])`; `min_delta` in native signed `i32`/`i64`; unsigned relative delta `delta.wrapping_sub(min_delta).cast_unsigned()` (`u32`/`u64`) to prevent signed overflow.
   - Edge cases: `count == 0` -> 4-varint header (`[128, 4, 0, 0]`) or empty slice; `count == 1` -> 4-varint header ONLY (0 blocks); partial last block emits all `miniblocks_per_block` bit-width bytes (`0` for unused trailing miniblocks), zero-pads only the final active miniblock, and writes 0 bytes for unused trailing miniblocks. Width-0 constant-delta miniblocks emit 0 bytes.
5. **`encoding/delta_length_byte_array.rs` & `encoding/delta_byte_array/`:**
   - Composes `DeltaEncoder32`. `DELTA_BYTE_ARRAY` computes common prefix length via `u64::from_le_bytes` XOR + `trailing_zeros() / 8` (endian-independent), `prefix_len = 0` on first value, and `prefix_len + suffix_len == type_length` for `FIXED_LEN_BYTE_ARRAY`.
6. **`encoding/alp.rs` (`FLOAT` & `DOUBLE`, Parquet 2.14.0 `ALP = 10`):**
   - Exact wire format matching `crates/parkay/src/encoding/alp.rs`:
     - 7-byte header: `[0u8 /* ALP */, 0u8 /* FOR+bitpack */, log_vector_size (10 -> 1024), num_elements: i32 LE]`.
     - Offset table: `num_vectors * 4` bytes of `u32 LE` offsets **relative to `stream[7..]`** (start of offset table, NOT start of stream).
     - Per vector: `[exponent: u8 (<=10 f32 / <=18 f64)][factor: u8 (<=e)][num_exceptions: u16 LE][for: i32/i64 LE][bit_width: u8][packed_deltas][exception_positions: u16 LE * k][exception_values: f32/f64 LE * k]`.
   - **No "raw vector mode"** (does not exist in Parquet 2.14.0).
   - **Required encoder invariants:**
     - Verify every encoded float via `.to_bits()` round-trip equality so `-0.0` (which encodes as `0` -> decodes as `+0.0`), `NaN`, `±Inf`, and unrepresentable values are always emitted as exceptions.
     - Emit `exception_positions` in strictly ascending `0..vector_len` order (hits `AlpDecoder`'s zero-alloc `ExceptionState::SortedAt(0)` fast path).
     - Fill exception slots in the integer array with `min_encoded_int` (never `0`), keeping `bit_width` tight.
   - **2-level sampling & page fallback:** Run full `(e, f)` search (190 `DOUBLE` / 66 `FLOAT` pairs) **once per chunk** on 256 strided values (~50 µs) to cache top `K = 5` pairs; per 1,024-value vector test only those `K = 5` pairs on 32 strided values (early exit on 0 exceptions). Abort ALP on any page exceeding `0.95 * plain_bytes` (or first 2 vectors > 15% exceptions) and fall back to `BYTE_STREAM_SPLIT`/`PLAIN`; after 2 consecutive fallback pages, switch the remainder of the chunk off ALP.

#### Schema builder & wire (`src/schema/`)
- Produces the exact `schema::Schema` type used by the reader (iterative; zero recursion).
- **Depth & level ceiling:** Hard cap `depth <= u8::MAX` (`255`) and `definition_level`/`repetition_level <= u8::MAX` (`checked_add`), matching `Schema.depth_max: u8` and `Limits::schema_depth_max` (default `128`, validated against caller `Limits`). Widen `def_max + 1` / `rep_max + 1` to `usize` for histogram buffers.
- **Ergonomic scoped API:** `SchemaBuilder::new(root_name)` with `add_leaf(LeafSpec)`, closure-scoped `add_group(GroupSpec, |g| ...)` (impossible to leave groups unbalanced), and dedicated 3-level `add_list(name, repetition, elem_spec)` (enforcing `"list"` repeated group naming so readers never misclassify as 2-level struct list) and `add_map(name, repetition, key_spec, val_spec)` (enforcing `"key_value"` group + `Repetition::Required` key, without deprecated `MAP_KEY_VALUE`). Rejects empty groups (0 children), duplicate sibling field names, `FLBA(0)`, and invalid decimal `precision`/`scale` (verified by exact compile-time integer table for `FLBA(n)` max precision).
- **`SchemaElement` root / group / leaf wire rules:** Root omits `type` and `repetition_type`, sets `num_children`; inner groups omit `type`, set `repetition_type` and `num_children`; leaves set `type` and `repetition_type`, omit `num_children`.
- **Exact `LogicalType` (field 10) + `ConvertedType` (field 6) emission table:**
  - `String` -> `LogicalType::String` + `ConvertedType::UTF8`
  - `Enum` -> `LogicalType::Enum` + `ConvertedType::ENUM`
  - `Json` / `Bson` -> field 10 + `ConvertedType::JSON` / `BSON`
  - `Date` -> `LogicalType::Date` + `ConvertedType::DATE`
  - `List` / `Map` -> field 10 + `ConvertedType::LIST` / `MAP`
  - `Integer { bit_width, signed }` -> field 10 + `INT_{8,16,32,64}` / `UINT_{8,16,32,64}`
  - `Decimal { scale, precision }` -> field 10 + `ConvertedType::DECIMAL` + `SchemaElement.{scale (7), precision (8)}`
  - `Time { adjusted_to_utc, unit }` -> field 10 + (`TIME_MILLIS` / `TIME_MICROS` **ONLY if `adjusted_to_utc == true`**; never for `Nanoseconds` or `adjusted_to_utc == false`)
  - `Timestamp { adjusted_to_utc, unit }` -> field 10 + (`TIMESTAMP_MILLIS` / `TIMESTAMP_MICROS` **ONLY if `adjusted_to_utc == true`**; never for `Nanoseconds` or `adjusted_to_utc == false`)
  - `Uuid`, `Float16`, `Unknown`, `Variant`, `Geometry`, `Geography`, `File` -> field 10 **ONLY** (no `ConvertedType`)
  - `Interval` (`FLBA(12)`), `MapKeyValue` -> **`ConvertedType` (field 6) ONLY** (no `LogicalType` union member exists in `parquet.thrift:505`!)

#### Page index & Bloom filter encoders (`src/index/`)
- **`encode_offset_index` (`index/offset_index.rs`):** Encodes `PageLocation { offset, compressed_page_size: header_len + body_compressed_len, first_row_index }` and optional `unencoded_byte_array_data_bytes` (`PhysicalType::ByteArray` only, excluding 4-byte PLAIN length prefixes, summed per row occurrence for dictionary pages).
- **`encode_column_index` (`index/column_index.rs`):** Encodes `1: null_pages`, `2: min_values`, `3: max_values`, `4: boundary_order` (computed strictly **after** truncation via `order.rs`; all-null -> `Unordered`), `5: null_counts`, optional `6: repetition_level_histograms` (omitted when `max_rep == 0`) / `7: definition_level_histograms` (omitted when `max_def <= 1`), and `8: nan_counts` (`FLOAT`/`DOUBLE`/`FLOAT16`). Never emits `ColumnIndex` without `OffsetIndex`.
- **`BloomFilterBuilder` (`index/bloom.rs`):**
  - Reuses `SALT`, `BLOCK_SIZE = 32`, `xxh64(bytes, 0)`. Ignores/rejects Bloom opt-in on `BOOLEAN` (unsupported by spec) and omits Bloom filter on all-null chunks (`ndv == 0`).
  - **Sizing formula (Tier 9 `parquet-format#547`):** Uses the `parquet-cpp`/`arrow-rs` SBBF formula (`num_bits = -8 * ndv / ln(1 - fpp^(1/8))`, rounded up to power of two in `[32, max_bytes]`, `max_bytes <= 1 GiB`, `0.0 < fpp < 1.0`).
  - **Float `-0.0` correctness (zero false negatives!):** Always hashes **raw PLAIN IEEE-754 little-endian bytes** (matching `parquet.thrift:799-800`, `BloomFilter::might_contain_f32/f64`, `FloatOrder::Total`, and `arrow-rs`). Never replaces `-0.0` with `+0.0`. Optionally, when `-0.0` is inserted, may *also* insert `+0.0` (a legal false positive for external SQL readers that only probe `+0.0`, while keeping `-0.0` intact).
  - **Three memory-bounded modes:**
    1. *Dictionary fast path:* Allocates **0 bytes** while dictionary-encoded; at `finish_chunk()`, sizes once to exact dictionary cardinality and hashes each unique dictionary entry once.
    2. *Explicit `bloom_filter_ndv: Some(ndv)`:* Allocates exact target bitset directly.
    3. *Unknown NDV on plain/fallback chunks (wide-table safe):* Starts in `BufferedHashes` storing up to `4,096` `u64` `XXH64` hashes (`32 KiB`) so wide-table small chunks sort/dedup and size directly without allocating 1 MiB. Only if a chunk exceeds 4,096 non-null plain values does it allocate a foldable bitset capped at `min(max_bytes, optimal_sbbf_bytes(row_group_row_count_est, fpp))`. At `finish_chunk()`, estimates NDV from one popcount pass ($\hat{n} = -32B \ln(1 - \text{popcount}/(256B))$) and folds adjacent block pairs (`block[i] = block[2*i] | block[2*i + 1]`) until target FPP is met—exact with zero false negatives because `((h >> 32) * 2^k) >> 32 == (h >> 32) >> (32 - k)`.

---

### Layer 3: Core Sans-I/O Writer (`src/write/`)

#### Footer & chunk metadata encoders (`src/write/file.rs`)
- Direct Thrift writers over `thrift::CompactWriter`:
  - **`FileMetaData.version`:** Always emits **`1`** per `format/parquet.thrift:1410-1413` ("For maximum compatibility with readers, writers should always populate `1` for version", accepted by all modern readers alongside `DataPageV2`).
  - **`FileMetaData.column_orders`:** Always emitted with length **exactly `schema.column_count()`** (`TypeDefined` by default; `Ieee754Total` for floats or `Int96Timestamp` for `INT96` if configured).
  - **`ColumnChunk`:** Always writes `2: required i64 file_offset = 0`, `3: meta_data`, and paired `(offset_index_offset, offset_index_length)` / `(column_index_offset, column_index_length)` with `length > 0`.
  - **`ColumnMetaData`:** Writes `encodings` (field 2, every encoding used including `RLE` for V1 levels), `encoding_stats` (field 13, omitting any `count == 0` entries so `is_all_dictionary()` stays exact!), `bloom_filter_offset` (field 14), `bloom_filter_length` (field 15), `size_statistics` (field 16), `geospatial_statistics` (field 17).
  - **`RowGroup`:** Writes `columns`, `total_byte_size`, `num_rows`, optional `sorting_columns` (so `parkay-datafusion` persists `order_requirements`), `file_offset`, `total_compressed_size`, and `ordinal` (only when `rg_idx <= i16::MAX`).
  - **`Statistics`:** Writes `null_count`, `distinct_count` (**only when exact**: all-dictionary or all-null = 0), `min_value`/`max_value`, `is_min_value_exact`/`is_max_value_exact`, and **`nan_count` (field 9, always written for `FLOAT`/`DOUBLE`/`FLOAT16` even when `0`)**. Deprecated `min`/`max` (fields 2/1) are omitted by default, and even under `Portable` are emitted **only** for signed-order types (`BOOLEAN`, signed `INT32`/`INT64`, `DATE`, `TIME`, `TIMESTAMP`).

#### Input API (`src/write/input.rs`) — Zero-copy leaf-slot-aligned contract

```rust
/// Borrowed validity or boolean bitmap with arbitrary starting bit offset.
#[derive(Debug, Clone, Copy)]
pub struct BitSlice<'a> {
    bytes: &'a [u8],
    bit_offset: usize,
    len: usize,
}

/// Nullability bitmap for a flat column or dictionary values array.
#[derive(Debug, Clone, Copy)]
pub enum ValidityInput<'a> {
    AllValid,
    AllNull,
    Bitmap(BitSlice<'a>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NarrowIntInput { I8, U8, I16, U16 }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecimalInputWidth { Decimal32, Decimal64, Decimal128, Decimal256 }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictionaryKeyWidth { I8, U8, I16, U16, I32, U32, I64, U64 }

/// Pre-dictionary values passed with `ValuesInput::Dictionary`.
#[derive(Debug, Clone, Copy)]
pub struct DictionaryValuesInput<'a> {
    values: &'a ValuesInput<'a>, // non-Dictionary variant
    validity: ValidityInput<'a>, // Arrow allows nulls inside DictionaryArray::values()!
    len: u32,
    /// Optional stable identity (e.g. Arc buffer pointer) so consecutive batches sharing
    /// the same dictionary reuse the `input_code -> chunk_dict_id` remap table.
    identity: Option<u64>,
}

/// Physical input layout for a batch of leaf slots.
#[derive(Debug, Clone, Copy)]
pub enum ValuesInput<'a> {
    /// Zero-buffer sentinel for `NullArray` / all-null batches (`def < def_max` everywhere).
    AllNull,
    /// Fixed-width LE values already in physical width (`INT32`, `INT64`, `FLOAT`, `DOUBLE`, `FLBA`, `INT96`).
    Fixed { values: &'a [u8], value_size: u32 },
    /// Narrow ints widened to `INT32` on the fly.
    NarrowInt { values: &'a [u8], width: NarrowIntInput },
    /// Arrow `Decimal32/64/128/256` -> `INT32`/`INT64`/`FLBA(type_length)`/`BYTE_ARRAY`
    /// (verifies dropped high sign-extension bytes -> `WriteError::DecimalOutOfRange`;
    /// minimal >=1 B big-endian for `BYTE_ARRAY`).
    Decimal { values: &'a [u8], input_width: DecimalInputWidth },
    /// Packed LSB-first booleans (`BOOLEAN`).
    Bitmap(BitSlice<'a>),
    /// 32-bit LE offsets (`slot_count + 1` entries; `offsets[0]` may be > 0 for sliced arrays).
    ByteArray32 { values: &'a [u8], offsets: &'a [u8] },
    /// 64-bit LE offsets (`slot_count + 1` entries; `offsets[0]` may be > 0; rejects item > i32::MAX).
    ByteArray64 { values: &'a [u8], offsets: &'a [u8] },
    /// 16-byte German views (`Utf8View`/`BinaryView`).
    ByteView { views: &'a [u8], buffers: &'a [&'a [u8]] },
    /// Pre-dictionary input (Arrow `DictionaryArray` or constant vector).
    Dictionary {
        keys: &'a [u8],
        key_width: DictionaryKeyWidth,
        dictionary: DictionaryValuesInput<'a>,
    },
}

/// One batch of rows for a single leaf column.
#[derive(Debug, Clone, Copy)]
pub struct ColumnInput<'a> {
    values: ValuesInput<'a>,
    /// Flat columns (`def_max == 1`, `rep_max == 0`) only; must be `None` when levels are passed.
    validity: Option<ValidityInput<'a>>,
    /// Nested columns (`def_max > 1` or `rep_max > 0`).
    definition_levels: Option<&'a [u8]>,
    /// Repeated columns (`rep_max > 0`).
    repetition_levels: Option<&'a [u8]>,
    /// Top-level rows in this batch (`0` is a validated no-op).
    row_count: u32,
}
```

**Critical input alignment & validation invariants (checked once per batch, never per value in inner loops):**
1. **Leaf-slot alignment:** `values` MUST have `slot_count == count(def_level >= D_R)` slots (for all flat and `Struct`-nested columns, `D_R == 0` so `slot_count == row_count`, 100% zero-copy from Arrow!). `ColumnWriter` advances its slot cursor on `def >= D_R`, encodes a physical value **only** when `def == def_level_max`, and completely ignores (never reads, validates, hashes, or collects stats on) masked null slots where `D_R <= def < def_level_max` (preventing garbage inside null Arrow `Struct` children or null `Dictionary` keys from leaking!).
2. **`ByteView` untrusted-input safety:** On non-null slots, validates `len <= i32::MAX`, `buf_idx < buffers.len()`, `offset.checked_add(len) <= buffers[buf_idx].len()`, masks trailing inline bytes `view[4 + len .. 16]` for `len <= 12`, and reads/verifies the 4-byte prefix from the buffer for `len > 12`.
3. **`Dictionary` input safety:** Validates non-null keys (`0 <= key < dict.len()` for signed/unsigned `DictionaryKeyWidth`); folds null dictionary entries (`dict.validity.is_null(key)`) into logical nulls (lowering `def_level` from `def_max` to `def_max - 1`, or returning `WriteError::UnexpectedValidity` if leaf is `Required`); lazily remaps only **referenced** input codes into the chunk dictionary (caching the remap table while `dictionary.identity` matches); materializes `Dictionary<K, Boolean>` since Parquet forbids dictionaries on `BOOLEAN`.
4. **UTF-8 validation:** Controlled by `WriterOptions::with_validate_utf8(bool)` (default `true` via `simdutf8` for raw `parkay::write` safety; `parkay-arrow` sets `false` for Arrow `Utf8`/`LargeUtf8`/`Utf8View`, which are already UTF-8 guaranteed).

#### Dictionary encoder (`src/write/dictionary.rs`)
- **Hash table:** `hashbrown::HashTable` + `foldhash::fast::FixedState`.
- **Float hashing:** Always hash and compare `FLOAT`, `DOUBLE`, and `FLOAT16` by **exact `.to_bits()`** (prevents `NaN != NaN` O(N²) probe-chain DoS and guarantees bit-exact round-trips for `-0.0` / NaN payloads).
- **Compact memory layout (wide-table safe):**
  - 4-byte fixed keys: store `(value: u32, dict_id: u32)` = **8 B** (no stored `u64` hash—`foldhash` on `u32` is 2–3 cycles, halving table RAM and doubling L1/L2 residency).
  - 8-byte fixed keys: store `(value: u64, dict_id: u32)` = **16 B** (no stored `u64` hash).
  - `BYTE_ARRAY` / wide `FLBA`: store `(hash: u64, dict_id: u32)` (**16 B**) in `HashTable` indexing into a single `views: Vec<ByteView16>` backed by **geometric slabs** (`16 KiB → 64 KiB → 256 KiB → 1 MiB cap`) so low-cardinality wide tables never pre-allocate 1 MiB per column.
  - Small direct-mapped adjacent-key cache for clustered/sorted runs.
- **Hard limits & two-stage early abandonment:**
  - Caps: `dictionary_page_size_limit = 1 MiB` AND **`dictionary_entry_count_limit = 65_536`** (16-bit codes; caps dictionary hash table RAM at ~1.5–3 MiB/col instead of 7–11 MiB/col!).
  - **Checkpoint 1 (`N = 4,096` non-null values, non-`Dictionary` input):** Abandon if `distinct >= 4,000` (> 97.6% unique — catches UUIDs/timestamps/random floats while preserving medium-cardinality `D = 8,000..50,000` columns that compress 8–12×!).
  - **Checkpoint 2 (page boundaries once `dict_bytes > limit / 4`):** Abandon if marginal uniqueness `delta_distinct / delta_values > 0.90` (catches sorted-prefix-then-unique columns without hashing the remaining 768 KiB).
- **Mid-page fallback & zero-orphan-dictionary invariant:**
  - `dict.get(id)` is O(1) via ID-indexed value/view arrays (no duplicate raw-value buffer).
  - **Before page 0 is flushed (for ANY reason—abandonment OR cap hit):** Re-encode `buffered_dict_ids` via `dict.get(id)` into the selector/fallback encoder, then **drop and free** the dictionary hash table and slabs (0 B retained) and emit **no `DictionaryPage`** (prevents orphan dictionary pages, which violate Parkay's reader!).
  - **On page `K > 0` cap hit:** Flush the open page immediately as a valid partial `RLE_DICTIONARY` page (all buffered IDs exist in the frozen dictionary), then switch subsequent values to fallback. (If mid-record on a V2 repeated column, allow the soft cap to absorb the rest of the current record up to `page_size_max` and flush at the next `rep == 0`.)
  - **All-null chunk / all-null page:** Never emit a 0-entry `DictionaryPage`. Inside an active dictionary chunk, an all-null data page keeps dictionary encoding (`[bit_width]` + 0 runs) so `is_all_dictionary()` remains true.

#### Encoding selection under a byte budget (`src/write/selector.rs`, Step 11c)
- Configured by `EncodingPolicy::{Auto, Explicit(Encoding)}`.
- **`Auto` algorithm (output-domain honest, cache-bounded):**
  1. **Dual-bounded sample:** `min(4_096 non-null values, 64 KiB raw payload)` (if `< 256` values, pick `PLAIN` immediately).
  2. **O(256) cheap pre-filters:**
     - Exclude `BYTE_STREAM_SPLIT` whenever `codec == Uncompressed` (`BSS` has identical uncompressed size to `PLAIN`!).
     - Skip `DELTA_BYTE_ARRAY` unless the first 256 adjacent pairs have `>= 10%` shared prefix bytes.
     - Skip `ALP` if the 256-value coarse `(e, f)` probe yields `> 10%` exceptions.
  3. **Measure in the actual output domain (using `Compressors::{page_scratch, compress_scratch}`):**
     - `codec == Uncompressed`: compare exact encoded byte sizes (`BSS` excluded).
     - `codec != Uncompressed`: compress each surviving candidate's sample (`<= 32 KiB` for Zstd/Gzip, `<= 64 KiB` for LZ4/Snappy) with a **level-capped probe** (`Zstd(level.min(1))`, `Gzip(1)`) so `BYTE_STREAM_SPLIT` and `DELTA_*` are judged honestly on actual post-compression bytes (~50–100 µs/candidate, never running `Zstd(19)` during sampling!).
  4. **Decode-cost-weighted win margins over `PLAIN`:**
     - `DELTA_BINARY_PACKED`, `BYTE_STREAM_SPLIT`, `ALP`, `RLE` (`BOOLEAN`): must beat `PLAIN` by **≥ 10%**.
     - `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`: must beat `PLAIN` by **≥ 15%** (offsetting slower reader decode).
  5. Lock the winner for the row group (except `ALP`, which retains its per-page fallback escape hatch).

#### Statistics accumulator (`src/write/stats/`, Step 11b)
Guarantees 100% compliance with `format/parquet.thrift` and [`docs/subsystems/pruning.md`](pruning.md):
- **Fast paths per type:**
  - Fixed-width primitives (`INT32`/`INT64`/`FLOAT`/`DOUBLE`): direct branchless sequential SIMD-friendly min/max pass over input slices (auto-vectorized by LLVM).
  - Dictionary pages: `record_page_dict_ids` runs once at page flush (or page-0 abandonment) over `&page_dict_ids` using a reusable `page_seen` bitset (zero per-row stats work during dictionary ingest, zero `memcmp` on repeats, zero byte copies until page flush; NaN occurrence scan only runs if a float page actually saw a NaN entry). Chunk stats fold page extremes.
- **Float exactness (`FLOAT`, `DOUBLE`, `FLOAT16`):**
  - Always count and emit `nan_count` (even `0`). Exclude `NaN` from `min_value`/`max_value` under `TypeDefined`.
  - Canonicalize `min == +0.0 -> -0.0` and `max == -0.0 -> +0.0`.
  - **All-NaN page under `TypeDefined`:** Suppress `ColumnIndex` for the chunk (still emit `OffsetIndex` + chunk `Statistics` with `nan_count` and omitted min/max). Under `Ieee754Total`, emit IEEE-754 total-order min/max NaNs.
- **Undefined-order types:** `INT96` (under `TypeDefined`), `INTERVAL`, `UNKNOWN`, `GEOMETRY`, `GEOGRAPHY`, `VARIANT`, `FILE` omit `Statistics.{min_value, max_value}` and suppress `ColumnIndex` (keeping `OffsetIndex`).
- **Geospatial (`GEOMETRY` vs `GEOGRAPHY`):**
  - Iterative WKB parser (max nesting depth 64; malformed WKB fails closed by omitting `GeospatialStatistics` or returning typed error per option).
  - Emits sorted deduplicated ISO WKB `geospatial_types` (field 2).
  - Emits planar vertex `BoundingBox` (`xmin/xmax/ymin/ymax`, optional complete `z`/`m` pairs, ignoring NaNs, omitting `bbox` on empty/all-null/all-NaN chunks) for **`GEOMETRY` only**; omits `bbox` for **`GEOGRAPHY`** until spherical geodesic arc/antimeridian/pole bbox is implemented (preventing unsound antimeridian row drops!).
- **Binary & UTF-8 truncation (`statistics_truncate_length`, `column_index_truncate_length`):**
  - Applies UTF-8-aware truncation to `LogicalType::{String, Enum, Json}` (and byte-level truncation to raw `BYTE_ARRAY` / `FLBA`, excluding `Decimal` and `Float16`).
  - `min_value`: prefix backed up to valid UTF-8 char boundary; `is_min_value_exact = false`.
  - `max_value`: prefix backed up to valid UTF-8 char boundary, increment trailing scalar value (`'\u{D7FF}' -> '\u{E000}'` skipping surrogates; backtrack/carry on `'\u{10FFFF}'` or if UTF-8 byte length expands past `N` bytes, e.g. `U+007F -> U+0080`; binary carries across trailing `0xFF`). If non-UTF-8 reaches `stats.rs` with `validate_utf8 == false`, falls back safely without panicking.
  - **Unincrementable `max_value`:** Omit `max_value` in chunk `Statistics`; in **`ColumnIndex`**, store the **untruncated** exact `max_value` for that page (never `b""` on a non-null page!), or suppress `ColumnIndex` if it exceeds `page_index_size_max`.
  - **Post-truncation `BoundaryOrder`:** Always compute `ColumnIndex.boundary_order` strictly **after** truncation (all-null -> `Unordered`), preventing truncation from inverting monotonic page bounds.

#### Page & row-group sizing, options & compatibility profiles (`src/write/options.rs`)

| Parameter | Default | Rationale |
|---|---|---|
| `data_page_size_target` | `1 MiB` uncompressed | Soft target; cache-resident decompression |
| `data_page_row_count_limit` | `20_000` rows | Fine-grained `ColumnIndex` page pruning & point lookups (Tier 9 `arrow#15220`) |
| `page_size_max` (`Limits`) | `i32::MAX` (~2 GiB) | Hard wire ceiling (allows oversized single giant records to succeed cleanly) |
| `dictionary_page_size_limit` | `1 MiB` | Caps dictionary page & read-time gather footprint |
| `dictionary_entry_count_limit` | `65_536` entries | Keeps dictionary codes `<= 16` bits and hash tables `<= 1.5–3 MiB/col` |
| `row_group_row_count_limit` | `1_000_000` rows | Balances compression, parallelism, and pruning |
| `row_group_size_target` | `None` (optional `Option<u64>`, e.g. `128 MiB`) | When set, splits row groups on encoded uncompressed bytes (`flushed_uncompressed + open_page + dict_plain`) |
| `write_checksums` | `true` | Hardware CRC-32 (`crc32fast`) |
| `statistics_level` | `StatisticsLevel::Page` (`None` / `Chunk` / `Page`) | Contiguous tail `ColumnIndex` + `OffsetIndex` on by default |
| `statistics_truncate_length` | `Some(64)` | Row-group `Statistics` min/max cap |
| `column_index_truncate_length` | `Some(64)` (configurable separately, e.g. `Some(16)`) | Matches DataFusion 56's separate `column_index_truncate_length` |
| `bloom_filter` | Off by default (per-column opt-in, FPP `0.05`, max `1 MiB`, optional `ndv`) | Zero RAM when disabled |
| `validate_utf8` | `true` (`false` in `parkay-arrow` for Arrow UTF-8) | Safe raw core without double-scanning validated Arrow strings |

- **Construction:** `WriterOptions::from_profile(CompatibilityProfile)` (avoids setter-ordering clobber), with per-column overrides via `ColumnWriterOptions` keyed by leaf column index (`u32`) or structured path (`&[&str]`, plus dotted-path lookup for DF56). Also carries `created_by`, `key_value_metadata`, `sorting_columns`, and `Limits`.

| Profile | Page Version | Dict Encoding (dict / data) | Default Codec | Allowed Encodings |
|---|---|---|---|---|
| `CompatibilityProfile::Portable` *(default — mirrors `arrow-rs`)* | `DataPageV1` | `PLAIN_DICTIONARY` / `PLAIN_DICTIONARY` | `Uncompressed` | `PLAIN`, `PLAIN_DICTIONARY`, `RLE` (levels) |
| `CompatibilityProfile::Modern` | `DataPageV2` | `PLAIN` / `RLE_DICTIONARY` | `Zstd(3)` | `PLAIN`, `RLE_DICTIONARY`, `RLE` (booleans & levels), `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, `BYTE_STREAM_SPLIT` |
| `CompatibilityProfile::Compact` | `DataPageV2` | `PLAIN` / `RLE_DICTIONARY` | `Zstd(3)` | Everything in `Modern` + `ALP` (`FLOAT`/`DOUBLE`) |

*(All three profiles emit `FileMetaData.version = 1` per `parquet.thrift:1410-1413`. `WriterOptions::new()` defaults to `CompatibilityProfile::Portable` to mirror `arrow-rs` `WriterProperties::default()`, while `parkay-datafusion` inherits DataFusion 56's `TableParquetOptions` default of `Zstd(3)`.)*

#### Nested writer & Dremel validation (`src/write/levels.rs`, Step 11d)
- **Full Dremel validation:** Validates `def_levels.len() == rep_levels.len()`, `def <= def_max`, `rep <= rep_max`, `count(rep == 0) == input.row_count`, `rep[0] == 0` at chunk start (and row-aligned batches, or documented mid-record continuation), and `LevelValidator`-equivalent legal transitions (`rep >= r` requires `def >= D_r` and previous entry had `def >= D_r`).
- **Record-aligned pages (both V2 and V1 when `write_page_index` is enabled):** Flushes only at `rep_level == 0`. A single giant record exceeding `data_page_size_target` (1 MiB) or `data_page_row_count_limit` (20,000) succeeds as one oversized page up to `min(page_size_max, i32::MAX)` (checking `header_len + compressed_size <= i32::MAX` and `num_values <= i32::MAX`). If V1 mode ever splits a giant record mid-row, both `OffsetIndex` and `ColumnIndex` are automatically suppressed for that column chunk.
- **Counts:** `ColumnMetaData.num_values` = total level entries; `DataPageHeaderV2.num_nulls` = `count(def < def_max)` (including empty/null lists so `num_values - num_nulls == physical_values_written`); `DataPageHeaderV2.num_rows` = `count(rep == 0)`.

#### Core sans-I/O usage sketch

```rust
let schema = SchemaBuilder::new("root")
    .add_leaf(LeafSpec::new("id", PhysicalType::Int64, Repetition::Required))
    .add_leaf(
        LeafSpec::new("name", PhysicalType::ByteArray, Repetition::Optional)
            .with_logical_type(LogicalType::String),
    )
    .build()?;

let options = WriterOptions::from_profile(CompatibilityProfile::Modern);
let mut file_writer = FileWriter::new(schema.clone(), options.clone())?;
sink.write_all(file_writer.magic_bytes())?; // "PAR1"

let mut compressors = Compressors::new();
let mut col_writers: Vec<ColumnWriter> = (0..schema.column_count())
    .map(|col_idx| ColumnWriter::new(&schema, col_idx, &options))
    .collect::<Result<_, _>>()?;
let mut chunk_bufs: Vec<ChunkBuffer> = (0..schema.column_count())
    .map(|_| ChunkBuffer::new())
    .collect();
let mut bloom_buf = Vec::new();

// Per row group (columns may run sequentially or on separate threads):
for (col, buf) in col_writers.iter_mut().zip(chunk_bufs.drain(..)) {
    col.begin_chunk(buf)?;
}
for (col, batch_input) in col_writers.iter_mut().zip(&batch_inputs) {
    col.write_batch(*batch_input, &mut compressors)?;
}

let mut rg = file_writer.begin_row_group(row_count)?;
for col in &mut col_writers {
    let chunk = col.finish_chunk(&mut compressors)?;
    if let Some(dict) = chunk.dictionary_page_bytes() {
        sink.write_all(dict)?;
    }
    sink.write_all(chunk.data_page_bytes())?;
    let (meta, buf) = chunk.into_parts();
    rg.add_column_chunk(meta)?;
    chunk_bufs.push(buf); // recycled zero-alloc for the next row group
}
bloom_buf.clear();
rg.finish(&mut bloom_buf)?; // atomically advances file cursor & writes Bloom filters
if !bloom_buf.is_empty() {
    sink.write_all(&bloom_buf)?;
}

// End of file: contiguous [ColumnIndexes][OffsetIndexes][FileMetaData][len][PAR1]
let tail = file_writer.finish()?;
sink.write_all(&tail)?;
```

---

## Arrow & DataFusion 56 integrations (Step 11e)

### `crates/parkay-arrow/` (`write/` + shared `schema/`)
- **Schema conversion (`schema/write.rs`):**
  - Complete Arrow 60.2 -> Parquet mapping:
    - Primitives: `Boolean`, `Int8/16/32/64`, `UInt8/16/32/64`, `Float16`, `Float32`, `Float64`.
    - Decimals: `Decimal32` -> `INT32`, `Decimal64` -> `INT64`, `Decimal128` / `Decimal256` -> `FLBA(min_bytes(p))` (compile-time table; rejects `scale < 0`, `scale > precision`, `precision == 0`).
    - Binary/Strings: `Utf8`/`LargeUtf8`/`Utf8View` -> `BYTE_ARRAY` (`String`); `Binary`/`LargeBinary`/`BinaryView` -> `BYTE_ARRAY`; `FixedSizeBinary(n > 0)` -> `FLBA(n)` (`FixedSizeBinary(0)` rejected).
    - Temporal: `Date32` -> `INT32` `Date`; `Date64` -> `INT32` `Date` via `ms.div_euclid(86_400_000)` with `i32` bounds check; `Time32(Second)` -> `INT32` `Time(Millis, utc=false)` via `checked_mul(1_000)`; `Time32(Millisecond)` / `Time64(Micro|Nano)` -> `Time(..., utc=false)`; `Timestamp(Second, tz)` -> `INT64` `Timestamp(Millis, utc=tz.is_some())` via `checked_mul(1_000)`; `Timestamp(Milli|Micro|Nano, tz)` -> `Timestamp(..., utc=tz.is_some())`; `Duration(_)` -> `INT64`; `Interval(YearMonth | DayTime | MonthDayNano)` -> `FLBA(12)` `ConvertedType::INTERVAL` (with checked `nanos / 1_000_000` -> `u32`/`i32` validation).
    - Special & nested: `Null` -> `OPTIONAL INT32` (`Unknown`); `Dictionary<K, V>` -> unwrapped `V` (dictionary enabled, except `Boolean` materialized); `Struct` (non-empty; `Struct(Fields::empty())` rejected); `List`/`LargeList`/`FixedSizeList`/`ListView`/`LargeListView` -> 3-level `"list"`; `Map` -> `"key_value"` (`Required` key); `RunEndEncoded`/`Union` rejected with `ArrowError::UnsupportedType`.
    - Metadata & extensions: propagates `"PARQUET:field_id"` into `SchemaElement.field_id`; strictly validates canonical extension types (`"arrow.uuid"` on `FixedSizeBinary(16)`, `"arrow.json"` on UTF-8, `"parquet.variant"` on `Struct`, `"geoarrow.wkb"` on binary with safe JSON `"crs"`/`"edges"` parsing); embeds `"ARROW:schema"` IPC message via `arrow-ipc` (`IpcDataGenerator`, works with `default-features = false`) unless disabled.
- **Sliced & masked nested arrays:**
  - Always applies `array.offset()` when slicing `PrimitiveArray`, `FixedSizeBinaryArray`, `BooleanArray`, `NullBuffer`, `StringArray`/`LargeStringArray` (`offsets[0] > 0`), `ListArray`, `FixedSizeListArray`, `MapArray`, and `StructArray`.
  - Depth-bounded nested level extractor (`ExtractCtx::walk_range`, strictly bounded by `steps.len() <= u8::MAX = 255`) pre-downcasts containers into `ResolvedStep<'a>`, collapses consecutive non-null `Struct` steps, and tracks contiguous live leaf ranges with zero allocation on the common unmasked path.
  - Detects masked child slots (`FixedSizeList` null rows with `size > 0`, `List`/`Map` null rows with `offsets[i + 1] > offsets[i]`, non-contiguous `ListView`): takes the **zero-copy contiguous fast path** whenever no child slots are skipped, and compacts live leaf slots (or emits contiguous sub-runs) on the slow path so masked garbage never leaks.
- **Three writer surfaces (mirroring `read/`):**
  1. **`ArrowPushEncoder`** (sans-I/O, mirrors `ParquetPushDecoder`): slices oversized `RecordBatch`es to bounded chunk sizes, exposes `memory_usage_bytes()`, and yields owned `Bytes` chunks on row-group flush / `finish()`.
  2. **`ArrowWriter<W: std::io::Write>`** (synchronous): wraps `ArrowPushEncoder` + `W`.
  3. **`AsyncArrowWriter<W: AsyncFileWriter>`** (behind `async = ["dep:futures-core"]`, runtime-agnostic!): defines `pub trait AsyncFileWriter: Send { fn write(&mut self, data: Bytes) -> BoxFuture<'_, Result<(), ArrowError>>; fn complete(&mut self) -> BoxFuture<'_, Result<(), ArrowError>>; fn abort(&mut self) -> BoxFuture<'_, Result<(), ArrowError>>; }`, mirroring `AsyncFileReader` with zero `tokio`/`futures-io` dependency and optional concurrent column encoding.

### `crates/parkay-datafusion/` (`write/` + `format.rs` + `options.rs`)
- Implement **`FileFormat::create_writer_physical_plan(&self, input, state, conf: FileSinkConfig, order_requirements: Option<LexRequirement>) -> Result<Arc<dyn ExecutionPlan>>`** returning **`DataSinkExec`** wrapping **`ParkaySink`** (which implements DataFusion 56's **`FileSink`** + `DataSink`, getting demuxing, Hive partitioning, and writer-schema projection for free).
- Retain all DF56 write settings in `ParkayOptions` (from `TableParquetOptions`): `compression`, `writer_version`, `dictionary_enabled`, `dictionary_page_size_limit`, `data_pagesize_limit`, `data_page_row_count_limit`, `max_row_group_size`, `max_row_group_bytes`, `statistics_enabled`, `statistics_truncate_length`, `column_index_truncate_length`, `bloom_filter_on_write`, `bloom_filter_fpp`, `bloom_filter_ndv`, `encoding`, `skip_arrow_metadata`, `created_by`, `write_batch_size`, `write_row_group_number_distinct_values`, `allow_single_file_parallelism`, `maximum_parallel_row_group_writers`, `maximum_buffered_record_batches_per_stream`, `column_specific_options: HashMap<String, ParquetColumnOptions>`, and `key_value_metadata`.
- Persist `order_requirements` into `RowGroup.sorting_columns`.
- Stream `Bytes` directly to `object_store::MultipartUpload` via `ObjectStoreWriter: AsyncFileWriter`, pipelining up to `max_concurrency` (default `4`) concurrent `put_part` requests with clean `abort()` on error.

---

## Verification, differential oracles & fuzzing

1. **Dual-reader differential oracle (every increment):** Every file produced by `parkay` / `parkay-arrow` is read back and compared bit-for-bit by **both** `parkay` / `parkay-arrow` AND `arrow-rs`'s `parquet` crate.
2. **Targeted edge-case matrix:**
   - Sliced Arrow arrays (`offset = 1, 7, 8, 9, 63, 64, 65`) across every array type.
   - `StructArray` with parent nulls + non-null garbage children; `FixedSizeListArray` (`size = 0, 1, 3`) with null rows + garbage children; `ListArray`/`MapArray` with non-empty null slices (`offsets[i+1] > offsets[i]`).
   - `List<List<Int32>>` covering `null`, `[]`, `[null]`, `[[]]`, `[[null]]`, mixed.
   - `DictionaryArray` with nulls inside `values()`, differing per-batch dictionaries, empty dict with all-null keys, signed/unsigned keys, `Dictionary<K, Boolean>`, nested `List<Dictionary>`/`Struct<Dictionary>`.
   - Giant single record (`> 1 MiB`, `> 20,000` elements) in V2 and V1; dictionary fallback on page 0 (abandonment AND 1 MiB cap) and page `1+`; all-NaN page under `TypeDefined` & `Ieee754Total`; `-0.0`/`+0.0` Bloom & stats; UTF-8 truncation across `U+D7FF`, `U+007F`, `U+10FFFF`, `0xFF`, and post-truncation `BoundaryOrder` inversion; 0-row files, 0-row batches, `"PARQUET:field_id"`, `ARROW:schema`, and `RowGroup.sorting_columns`.
3. **Pruning soundness oracle (Step 11b):** Run `ColumnPruner` and `arrow-rs` pruning across every written file (including NaNs, `±0.0`, all-null pages, truncated strings, decimals, unsigned ints, geospatial bboxes, and Bloom filters) asserting zero false exclusions vs brute-force scan.
4. **Property-based tests (`proptest`):** `CompactWriter` ↔ `CompactReader`, `pack_groups_*` ↔ `unpack_groups_*`, every encoding round-trip, UTF-8/binary truncation, and Bloom filter adjacent-pair folding (0 false negatives across all fold depths).
5. **Two fuzz targets:**
   - `fuzz/fuzz_targets/writer_roundtrip_arrow_diff.rs` (arbitrary valid schema + values + options -> write with Parkay -> verify `arrow-rs` and `parkay` read identical data).
   - `fuzz/fuzz_targets/writer_malformed_input.rs` (untrusted `SchemaBuilder`, `ColumnInput`, `FileWriter` with corrupt offsets/views/Dremel levels/keys/decimals/UTF-8/WKB -> assert zero panics and zero OOM).
6. **Benchmarks:** `crates/parkay/benches/writer.rs` & `crates/parkay-arrow/benches/arrow_write.rs` measuring throughput (MiB/s input) and compressed file size vs `arrow-rs` `parquet` and copy/codec floors ([`docs/perf/writer.md`](../perf/writer.md)).

---

## Staged implementation plan

Stacked on branch `feat/writer` in verified, benchmarked increments (`AGENTS.md` multi-increment rules):

| Step | Scope | Key deliverables |
|---|---|---|
| **11.0** | **Common / Read / Write refactor** | Pure zero-behavior-change reorganization across `parkay`, `parkay-arrow`, and `parkay-datafusion`: promote `schema/`, `order.rs`, `convert.rs`, `index/` to Layer 2 Common; move read-only subsystems under `read/` (incl. `parkay-arrow/src/read/unchecked.rs`); generalize `xtask/src/layers.rs` to enforce Common / Read / Write isolation across all 3 crates; update `ARCHITECTURE.md`, tests, benches, examples, and fuzz targets; full `cargo xtask check` green |
| **11a** | **Foundation & first writer slice** | `types::to_code`, `primitives` varint write & scalar bit-packing, `thrift::CompactWriter` (`list<bool>` `1`/`2`), `SchemaBuilder` + schema/footer encoders (`version = 1`, `file_offset = 0`, `ConvertedType` rules), `page/` `Compressors` (two-scratch, lazy Snappy, cached Gzip, safe Zstd/LZ4) & V1/V2 framing + CRC-32, `encoding/{plain,rle}` (56-group 1-bit fast path, `bit_width = 0`), `write/{options,input,dictionary,column,file}` (owned `ChunkBuffer`, flat required & nullable, `PLAIN` & dict with two-stage abandonment + zero-orphan rule, all physical types + narrow ints & decimals), dual-reader oracle tests, `benches/writer.rs` skeleton |
| **11b** | **Statistics, page indexes & Bloom filters** | `write/stats/` (exact min/max/null/mandatory `nan_count`/±0.0/UTF-8+binary truncation/post-truncation `BoundaryOrder`/all-NaN `ColumnIndex` suppression/page-flush dict `page_seen`/WKB `GEOMETRY` bbox + `geospatial_types`), `encoding_stats` (no `count == 0`), `column_orders`, contiguous tail `ColumnIndex` + `OffsetIndex` encoders, memory-bounded foldable `BloomFilterBuilder` (`BufferedHashes` + popcount NDV + raw-byte float hashing + dict fast path + atomic `rg.finish`), pruning soundness oracle tests |
| **11c** | **Remaining encodings & byte-budgeted selection** | `BYTE_STREAM_SPLIT`, native-width wrapping `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, `RLE` `BOOLEAN` (4B length prefix V1+V2), `ALP` (2-level sampling + page fallback + exact Parquet 2.14 wire layout), V2 skip-unshrunk + incompressible circuit breaker, `write/selector.rs` dual-bounded output-domain selector & `CompatibilityProfile` presets, throughput & size benchmarks vs `arrow-rs` |
| **11d** | **Nested writer** | `write/levels.rs` Dremel validator & streaming, record-aligned V2 & V1 pages (oversized single records up to `page_size_max`; auto-suppress page index on V1 mid-row split), repeated `OffsetIndex` row accounting, `SizeStatistics` level histograms, nested oracle + `writer_malformed_input` fuzz target |
| **11e** | **Arrow & DataFusion writers** | `parkay-arrow::write` (complete Arrow 60.2 type mapping, `"PARQUET:field_id"`, `ARROW:schema`, sliced/masked array handling, `ArrowPushEncoder`, `ArrowWriter`, runtime-agnostic `AsyncFileWriter` + `AsyncArrowWriter`, zero-copy `ByteView`/`Dictionary`, optional parallel column encoding) + `parkay-datafusion::write` (`create_writer_physical_plan`, `ParkaySink: FileSink`, `ObjectStoreWriter`, full DF56 `TableParquetOptions` write parity + `sorting_columns`), `benches/arrow_write.rs` |
| **11f** | **Modular Encryption writer** | `crypto/` `FileEncryptionProperties` & `ColumnEncryptor` (`AES_GCM_V1`, `AES_GCM_CTR_V1`, signed `PAR1` & encrypted `PARE` footers) behind `encryption` feature across `parkay`, `parkay-arrow`, and `parkay-datafusion` |

---

## Settled decisions (approved 2026-12-20)

1. **Architecture:** Option B (`common` / `read/` / `write/`) across `parkay`, `parkay-arrow`, and `parkay-datafusion`, enforced by `xtask/src/layers.rs` (Step 11.0).
2. **Dependencies (`crates/parkay/Cargo.toml`):** Add `hashbrown` (`default-features = false`) and `foldhash` for dictionary hashing; swap `brotli-decompressor` for `brotli` behind `brotli`; enable `"compress"` + `"alloc"` on `lzokay` behind `lzo` so every Parquet codec is supported symmetrically on read and write.
3. **Default `CompatibilityProfile`:** `CompatibilityProfile::Portable` (`DataPageV1`, `Uncompressed`, `PLAIN_DICTIONARY` + `PLAIN`, `1 MiB` / `20,000` rows, `1M` rows RG, `Page` stats, 64B truncate, `FileMetaData.version = 1`), mirroring `arrow-rs`'s `WriterProperties::default()`. `Modern` and `Compact` are opt-in via `WriterOptions::from_profile(...)`; `parkay-datafusion` honors DataFusion 56's `TableParquetOptions` defaults (`Zstd(3)`).
4. **Branch scope:** `feat/writer` covers Steps **11.0 → 11f** (including Modular Encryption writer).
