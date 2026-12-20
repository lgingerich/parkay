# Writing a Parquet file: cost sketch and measurement plan

> **Status (2026-12-20):** Pre-implementation cost sketch written before Step 11a code, following `AGENTS.md` and mirroring [`docs/perf/column-read.md`](column-read.md). Every expectation below is a hypothesis until benchmarked in release mode with `cargo xtask bench --bench writer`. The design is in [`docs/subsystems/writer.md`](../subsystems/writer.md).

Core writing (`parkay::writer`) is sans-I/O, so network and storage cost belongs to the caller (`parkay-arrow`, `parkay-datafusion`, or host engine). The core spends **memory**, **CPU**, and **output byte size** (which directly governs downstream storage, network, and reader decode cost).

---

## Storage & network cost (output layout)

- **Contiguous tail (`ColumnIndex + OffsetIndex + FileMetaData`):** Placing page indexes immediately before the footer ensures a reader's single speculative 512 KiB tail GET captures both footer and page indexes without extra round trips.
- **Per-row-group Bloom filters:** Placed right after each row group rather than in the tail, so multi-MiB Bloom bitsets never push page indexes out of the 512 KiB tail read and are fetched only when predicates survive statistics pruning.
- **Compression & encoding efficiency:**
  - Byte-budgeted honest encoding selection (Step 11c) targets smaller or equal file sizes than `arrow-rs` on analytical corpora (integers, timestamps, floats, low- and high-cardinality strings) without pathological expansion from bad heuristics.
  - V2 skip-unshrunk compression avoids paying both writer compression output bloat and reader decompression CPU on incompressible pages.
  - Always writing `ColumnMetaData.encoding_stats` lets readers take the dictionary-preserved fast path without scanning page headers.

---

## Memory budget

| Allocation | Lifetime | Expected footprint |
|---|---|---|
| `ColumnWriter` page staging buffer | Per column, reused across row groups | ~1 MiB (capped slab buffers; grows to `data_page_size_target`) |
| `ColumnWriter` dictionary table + string slabs | Per dictionary-enabled column, lazily allocated | `0 B` when disabled; up to ~1 MiB values + hash table (~1.5–2.5 MiB peak) when active; freed/reset on early abandonment |
| `ColumnWriter` Bloom filter | Per Bloom-enabled column, lazily allocated | `0 B` when disabled (default); `0 B` while chunk stays dictionary-encoded (built once at `finish_chunk` sized to exact dictionary NDV!); up to `max_bytes` (default 1 MiB) only on fallback |
| `ColumnWriter` page index buffers | Per column, lazily allocated | `0 B` when disabled; tens of bytes per page (flat `ValueSlab` for min/max, no `Vec<Vec<u8>>`) |
| `Compressors` scratch + codec context | Per worker thread (shared across columns) | One `CCtx` / encoder + one ~1 MiB compression scratch buffer per thread (not per column — avoids ~40% peak memory overhead on wide tables) |
| `FileWriter` tail metadata | Per file | Compact `RowGroup` summaries + serialized page indexes only (compressed page bytes are flushed to caller sink after each row group, never buffered for the whole file) |

**Steady-state rule:** After the first row group warms up high-water marks, writing subsequent row groups allocates nothing on the data plane.

---

## CPU: the floors

| Floor | What it stands for |
|---|---|
| `memcpy` of input values | Memory bandwidth floor for uncompressed `PLAIN` required columns. |
| Compression alone (`snap` / `lzzzz` / `zstd` / `libdeflater` into reused buffer) | Codec floor for compressed `PLAIN` columns; no writer can beat codec throughput on the same bytes. |
| Hash + lookup (`hashbrown` + `foldhash`) | Floor for dictionary encoding when hashing every non-null row (beaten only by `ValuesInput::Dictionary` pass-through!). |

Rates are reported in **input (uncompressed logical) bytes per second**, paired with **compressed output size ratio** so throughput wins that inflate file size are immediately visible.

---

## CPU: expected cost of each stage

| Stage | Expected cost | Why & what to watch |
|---|---|---|
| Page header & Thrift footer | Negligible (< 0.1%) | ~20–40 bytes written once per 20,000-row / 1 MiB page via streaming `CompactWriter` with zero AST allocation. |
| CRC-32 checksum | Small fraction of compression | `crc32fast` runs at ~110 GiB/s (~1.5–2% over LZ4, ~0% over Zstd). |
| Compression | Largest cost whenever a codec is enabled | Dominated by `libzstd` / `lzzzz` / `snap` / `libdeflater`. The goal is zero wasted work: reused contexts, single shared scratch buffer, no zero-fill, and skipping V2 compression when unshrunk. |
| 1-bit validity levels | Near memory bandwidth | `RleEncoder::encode_bitmap_1bit` operates 64 bits at a time: all-1/all-0 words collapse to RLE runs; mixed words copy straight as 1-bit bit-packed groups with zero unpacking. |
| Multi-bit levels (`2..=8`-bit) | Fast group-at-a-time pack | Encoded 8 values at a time with immediate bit-packed group flushing (Tier 9: up to 7.8× vs per-value encoding). |
| `PLAIN` fixed-width (required) | At the `memcpy` floor | Single slice copy + single-pass min/max stats (SIMD-friendly scalar loop). |
| `PLAIN` fixed-width (nullable) | Copy + validity filter + stats | Dense non-null compaction guided by 64-bit validity words (`trailing_zeros` / word fast path when all-valid). |
| Dictionary encoding (fixed & string) | Hash-table bound (L1/L2 while small; LLC misses above ~32K entries) | Inline values + stored `u64` hashes (no rehash on grow) + 16-byte German view keys + direct-mapped adjacent-key cache. **Early abandonment at 4,096 values** prevents wasting CPU hashing high-cardinality columns. |
| `ValuesInput::Dictionary` pass-through | Near copy speed | Inserts each unique dictionary entry once instead of hashing every row (Tier 9: 2.4–4.5×). |
| `DELTA_BINARY_PACKED` | Well above codec floor | Native `i32` / `i64` min-delta + scalar group bit-packing (Tier 9: 3.8–4.1× vs widened `i64`). |
| `BYTE_STREAM_SPLIT` | Near memory bandwidth | Blocked stack transpose (`W = 2, 4, 8, 16`) autovectorized by LLVM. |
| `ALP` (`FLOAT`/`DOUBLE`) | Fast on sampled vectors | Sampling runs once per chunk/page; vector encode is branchless multiply/round/FOR/bitpack. |
| Statistics | Amortized or fused | Computed while values are L1-resident; dictionary chunks compute chunk stats once over dictionary entries (Tier 9: up to 2.8×); `BYTE_ARRAY` copies bounds only on change. |
| Bloom filter | Negligible on dict chunks; `XXH64` bound on plain | Dictionary chunks hash each distinct entry once at flush (Tier 9: 27% faster); folding at flush is a linear bitwise-OR pass over the bitset. |

---

## Acceptance targets

- **Uncompressed required `PLAIN` (`INT32`/`INT64`, stats off):** within ~10–15% of the `memcpy` floor.
- **Compressed `PLAIN` (`LZ4_RAW`, `SNAPPY`, `ZSTD`):** near raw compression + one pass of stats/CRC, faster than `arrow-rs` `parquet` at matching settings.
- **Dictionary & string columns (low-card, medium-card, high-card fallback, `Utf8View`, pre-dictionary):** faster than `arrow-rs` `parquet` across all four regimes, with zero cliff on high-cardinality fallback thanks to early abandonment.
- **Encoding selection (`Auto`):** matches or beats `arrow-rs` default output file size while staying faster end-to-end on mixed analytical datasets (verified on ClickBench/TPC-H in `../columnar-bench` after Step 11e).
- **Peak memory on wide tables (e.g., 200 columns):** strictly bounded by lazy allocation + shared `Compressors` scratch, measurably lower than per-column scratch designs.

---

## Planned benchmark corpus (`crates/parkay/benches/writer.rs` & `crates/parkay-arrow/benches/arrow_write.rs`)

Built incrementally as Steps 11a–11e land:
1. **Step 11a:** `int32_plain`, `int64_plain`, `int32_lz4_raw`, `int32_zstd`, `int32_snappy`, `int32_nullable_half`, `int32_dict_low`, `int32_dict_high_fallback`, `string_plain_short`, `string_dict_short`, `string_view_dict`, `decimal16_plain`.
2. **Step 11b:** Same entries with stats + `ColumnIndex`/`OffsetIndex` + Bloom filter enabled (measuring marginal overhead of each).
3. **Step 11c:** `int64_delta_monotonic`, `double_alp_timeseries`, `double_bss_random`, `string_delta_urls`, `bool_rle`, and `auto_mixed_table` (measuring both MiB/s and compressed size ratio vs `arrow-rs`).
4. **Step 11d:** `optional_struct`, `list_int32`, `list_string`, `nested_list_struct`.
5. **Step 11e:** End-to-end Arrow `RecordBatch` write (flat, `Utf8View`, `DictionaryArray`, nested, 100-column wide table, sequential vs parallel columns) and DataFusion `COPY TO` / `INSERT INTO` benchmarks.
