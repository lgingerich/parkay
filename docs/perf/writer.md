# Writing a Parquet file: cost sketch and measurement plan

> **Status (2026-12-20, implemented Steps 11.0–11f):** Cost sketch plus initial release measurements on Apple Silicon (`cargo bench -p parkay --bench writer` and `cargo bench -p parkay-arrow --bench arrow_write`). The design is in [`docs/subsystems/writer.md`](../subsystems/writer.md).

Core writing (`parkay::write`) is sans-I/O, so network and storage cost belongs to the caller (`parkay-arrow`, `parkay-datafusion`, or host engine). The core spends **memory**, **CPU**, and **output byte size** (which directly governs downstream storage, network, and reader decode cost).

---

## Storage & network cost (output layout)

- **Contiguous tail (`ColumnIndex + OffsetIndex + FileMetaData`):** Placing page indexes immediately before the footer ensures a reader's single speculative 512 KiB tail GET captures both footer and page indexes without extra round trips.
- **Per-row-group Bloom filters:** Placed right after each row group rather than in the tail, so multi-MiB Bloom bitsets never push page indexes out of the 512 KiB tail read and are fetched only when predicates survive statistics pruning.
- **Compression & encoding efficiency:**
  - Dual-bounded output-domain `Auto` encoding selection (Step 11c: measuring compressed sample sizes with level-capped probes when compressed, and decode-cost-weighted margins) targets smaller or equal file sizes than `arrow-rs` on analytical corpora without pathological expansion or selecting `BYTE_STREAM_SPLIT` on uncompressed data.
  - V2 skip-unshrunk compression + incompressible circuit breaker avoids both compressed bloat and wasted compression/decompression CPU on incompressible pages.
  - Always writing `ColumnMetaData.encoding_stats` (without `count == 0` entries) lets readers take the dictionary-preserved fast path without scanning page headers.

---

## Memory budget

| Allocation | Lifetime | Expected footprint |
|---|---|---|
| `ChunkBuffer` (buffered compressed pages of open RG) | Owned by caller, reused across RGs via `begin_chunk` / `into_parts` | Sum across all columns of one row group: up to ~128 MiB uncompressed equivalent (typically 15–64 MiB compressed); **zero copy** to prepend `dictionary_page` before `data_pages` |
| `ColumnWriter` open page staging | Per column, reused across RGs | Small (levels + buffered dict IDs or open page values up to `data_page_size_target` ~1 MiB; geometric growth) |
| `ColumnWriter` dictionary table + geometric string slabs | Per dictionary-enabled column, lazily allocated; **freed** on page-0 abandonment | `0 B` when disabled or abandoned on page 0. Capped by `dictionary_page_size_limit = 1 MiB` AND `dictionary_entry_count_limit = 65_536`: **~1.1 MiB** max for `INT32` (8 B table entry, no stored hash), **~2.2 MiB** max for `INT64` (16 B entry), **~1.5–3.2 MiB** max for `BYTE_ARRAY` (`(u64, dict_id)` 16 B table entry + `ByteView16` array + geometric `16 KiB -> 1 MiB` slabs) |
| `ColumnWriter` Bloom filter | Per Bloom-enabled column, lazily allocated | `0 B` when disabled (default) or while chunk stays dictionary-encoded (built once at `finish_chunk` sized to exact dict NDV). Non-dict unknown-NDV chunks start in `BufferedHashes` (`<= 32 KiB` for 4,096 hashes) and only promote to a foldable bitset capped at `min(max_bytes, optimal_sbbf(rg_rows, fpp))` |
| `ColumnWriter` page index buffers | Per column, lazily allocated | `0 B` when disabled; flat `ValueSlab` (no `Vec<Vec<u8>>`) |
| `Compressors` contexts & scratch | Per worker thread (shared across columns) | **Two** monotonic scratch buffers (`page_scratch` + `compress_scratch`, ~2 MiB/thread, never zero-filled per page) + lazy codec contexts (`Zstd CCtx` ~1–2 MiB at level 3; lazy `Option<Box<snap::raw::Encoder>>`; small cached `libdeflater` level table) |
| `FileWriter` tail metadata | Per file | Compact `RowGroup` summaries + single flat `Vec<u8>` of serialized page indexes (`cols * row_groups * pages * 2 * column_index_truncate_length`; watch wide multi-RG files—lowering `column_index_truncate_length` to `16` cuts tail RAM by 4×) |

**Wide-table guardrails:**
- `row_group_size_target` (default `128 MiB`) is measured on **encoded uncompressed bytes** (`flushed_pages_uncompressed + open_page_bytes + dict_plain_bytes`), while `ColumnWriter::memory_usage_bytes()` lets `ArrowWriter` / `ParkaySink` enforce an optional `row_group_memory_limit` and slice oversized `RecordBatch`es before ingest.
- After the first row group warms up high-water capacities, writing subsequent row groups allocates nothing on the data plane.

---

## CPU: the floors

| Floor | What it stands for |
|---|---|
| `memcpy` of input values | Memory bandwidth floor for uncompressed `PLAIN` required columns. |
| Compression alone (`snap` / `lzzzz` / `zstd` / `libdeflater` into reused monotonic buffer) | Codec floor for compressed `PLAIN` columns; no writer can beat codec throughput on the same bytes. |
| Hash + lookup (`hashbrown` + `foldhash`) | Floor for dictionary encoding when hashing every non-null row (beaten only by `ValuesInput::Dictionary` pass-through). |

Rates are reported in **input (uncompressed logical) bytes per second**, paired with **compressed output size ratio** so throughput wins that inflate file size are immediately visible.

---

## CPU: expected cost of each stage

| Stage | Expected cost | Why & what to watch |
|---|---|---|
| Page header & Thrift footer | Negligible (< 0.1%) | ~20–40 bytes once per 20,000-row / 1 MiB page via streaming `CompactWriter` with zero AST allocation. |
| CRC-32 checksum | Small fraction of compression | `crc32fast` runs at ~110 GiB/s (~1.5–2% over LZ4, ~0% over Zstd). |
| Compression | Largest cost whenever a codec is enabled | Dominated by `libzstd` / `lzzzz` / `snap` / `libdeflater`. Zero wasted work: reused contexts, monotonic scratch (no zero-fill), and V2 incompressible circuit breaker (`4 -> 8 -> 16 -> 32` page backoff) avoiding 10–30× wasted Zstd CPU on incompressible columns. |
| 1-bit validity levels | Near memory bandwidth | `RleEncoder::encode_bitmap_1bit` operates in 64-bit words (56-group run cap, 9-byte unaligned loads, cross-batch `pending_bits`, masked tail). |
| Multi-bit levels (`2..=8`-bit) | Fast group-at-a-time pack | Encoded 8 values at a time with immediate bit-packed group flushing (Tier 9: up to 7.8× vs per-value). |
| `PLAIN` fixed-width (required) | At the `memcpy` floor | Single slice copy + single-pass SIMD-friendly min/max stats. |
| `PLAIN` fixed-width (nullable) | Copy + validity filter + stats | Dense non-null compaction guided by 64-bit validity words (`AllValid` word fast path). |
| Dictionary encoding (fixed & string) | Hash-table bound (L1/L2 while `<= 65K` entries) | Compact 8B/16B fixed entries (no stored hash), 16B `(hash, dict_id)` string entries + `ByteView16` + geometric slabs + adjacent-key cache. Two-stage abandonment (`>= 4,000 / 4,096` at checkpoint 1 + `> 90%` marginal at page boundaries) avoids both high-cardinality hashing cliffs and medium-cardinality false abandonment (`D = 8K..50K`). |
| `ValuesInput::Dictionary` pass-through | Near copy speed | Lazily inserts only referenced dictionary entries once and caches `input_code -> chunk_dict_id` across batches sharing `dictionary.identity` (Tier 9: 2.4–4.5×). |
| `Auto` encoding selector | ~50–200 µs/column once per RG | Dual-bounded sample (`min(4,096 values, 64 KiB)`), O(256) pre-filters, level-capped `Zstd(1)`/`Gzip(1)` probe on `<= 32 KiB`. |
| `DELTA_BINARY_PACKED` | Well above codec floor | Native `i32` / `i64` wrapping deltas + scalar group bit-packing (Tier 9: 3.8–4.1× vs widened `i64`). |
| `BYTE_STREAM_SPLIT` | Near memory bandwidth | Blocked stack transpose (`W = 2, 4, 8, 16`) autovectorized by LLVM. |
| `ALP` (`FLOAT`/`DOUBLE`) | Fast on sampled vectors | 2-level sampling (190-pair chunk search on 256 values -> top 5 cached -> 32-value vector test, early exit on 0 exceptions) + page-level fallback to `BSS`/`PLAIN` preventing +25–50% exception bloat. |
| Statistics | Amortized or fused | Fixed-width primitives use direct SIMD-friendly sequential min/max; `BYTE_ARRAY`/`FLBA` dictionary pages use ingest-time `page_seen` bitset (zero `memcmp` on repeats, zero byte copies until page flush). |
| Bloom filter | Negligible on dict chunks; `XXH64` bound on plain | Dictionary chunks hash each distinct entry once at flush (Tier 9: 27% faster); popcount NDV + adjacent-pair folding is one linear bitwise-OR pass. |

---

## Acceptance targets

- **Uncompressed required `PLAIN` (`INT32`/`INT64`, stats off):** within ~10–15% of the `memcpy` floor.
- **Compressed `PLAIN` (`LZ4_RAW`, `SNAPPY`, `ZSTD`):** near raw compression + one pass of stats/CRC, faster than `arrow-rs` `parquet` at matching settings.
- **Dictionary & string columns (low-card, medium-card `10K–15K`, high-card fallback, `Utf8View`, pre-dictionary):** faster than `arrow-rs` `parquet` across all regimes, matching or beating `arrow-rs` file size on medium cardinality (`10K–15K`) with zero cliff on high-cardinality fallback.
- **Encoding selection (`Auto`):** matches or beats `arrow-rs` default output file size while staying faster end-to-end on mixed analytical datasets (verified on ClickBench/TPC-H in `../columnar-bench` after Step 11e).
- **Peak memory on wide tables (e.g., 200–500 columns):** strictly bounded by 65K dict cap, geometric slabs, `BufferedHashes` Bloom start, and shared `Compressors` scratch.

---

## Measured results (2026-12-20, Apple Silicon, `bench` profile, matched `Zstd(3)`)

Paired Criterion runs comparing `pre-opt` (post-cleanup baseline `35c3c52`) vs post-optimization (`a509269`) against `arrow-rs` `parquet` 60.2 with matched `Zstd(3)` on all compressed benchmarks (`--warm-up-time 1 --measurement-time 2 --sample-size 20`).

### Core writer (`crates/parkay/benches/writer.rs`, 100,000 rows/chunk)

| Benchmark | `pre-opt` (`35c3c52`) | Optimized (`a509269`) | Delta | `arrow-rs` 60.2 (matched) | Parkay vs `arrow-rs` |
|---|---:|---:|---:|---:|---:|
| `write_i64_plain_uncompressed` | 61.32 µs (`12.15 GiB/s`) | **61.57 µs (`12.10 GiB/s`)** | +0.6% (noise) | 78.07 µs (`9.54 GiB/s`) | **1.27× faster** |
| `write_string_dict_zstd` | 1.522 ms (`1.22 GiB/s`) | **1.140 ms (`1.63 GiB/s`)** | **−25.1% (+33.6%)** | 1.986 ms (`960 MiB/s`) | **1.74× faster** |
| `write_i64_delta_zstd` (`Auto` vs explicit) | 269.5 µs (`2.77 GiB/s`) | **224.1 µs (`3.32 GiB/s`)** | **−16.3% (+19.5%)** | 213.5 µs (`3.49 GiB/s`) | 0.95× *(Parkay runs `Auto` selector + CRC-32)* |
| `write_f64_telemetry_zstd` (`Modern` BSS) | 723.4 µs (`1.03 GiB/s`) | **350.5 µs (`2.13 GiB/s`)** | **−51.9% (+107.9%)** | 420.3 µs (`1.77 GiB/s`) | **1.20× faster** |
| `write_f64_telemetry_zstd` (`Compact` ALP) | 876.5 µs (`871 MiB/s`) | **496.3 µs (`1.50 GiB/s`)** | **−43.5% (+76.9%)** | — | Parkay `Compact` (`Auto` ALP/BSS + `Zstd(3)` + CRC-32) |

### Arrow writer (`crates/parkay-arrow/benches/arrow_write.rs`, matched `Zstd(3)` + `V2` + `Page` stats)

| Benchmark | `pre-opt` (`35c3c52`) | Optimized (`a509269`) | Delta | `arrow-rs` 60.2 (`V2`, `Zstd(3)`) | Parkay vs `arrow-rs` |
|---|---:|---:|---:|---:|---:|
| `arrow_write_numeric_zstd3` | 2.284 ms (`841 MiB/s`) | **1.225 ms (`1.53 GiB/s`)** | **−46.2% (+86.0%)** | 4.549 ms (`422 MiB/s`) | **3.71× faster** |
| `arrow_write_string_view_zstd3` | 4.416 ms (`1.75 GiB/s`) | **3.789 ms (`2.04 GiB/s`)** | **−14.3% (+16.7%)** | 5.492 ms (`1.41 GiB/s`) | **1.45× faster** |
| `arrow_write_nested_list_struct_zstd3` | 2.907 ms (`477 MiB/s`) | **1.442 ms (`962 MiB/s`)** | **−50.3% (+101.2%)** | 2.082 ms (`666 MiB/s`) | **1.44× faster** |

### Optimizations kept, complexity rent, and pruned experiments

- **Kept (high payoff, low complexity, all safe Rust):**
  - **Branchless float slice stats (`write/stats/mod.rs`):** Removing per-element `if v.is_nan()` / `has_non_nan` branches let LLVM auto-vectorize `fmin`/`fmax` + NaN counts (−51.9% on `write_f64_telemetry_zstd/parkay_modern_bss`, −46.2% on `arrow_write_numeric_zstd3`, net fewer lines).
  - **Page-flush dictionary stats (`record_page_dict_ids`):** Eliminated per-row `stats.update_dict_id` calls from all flat/nested dict loops, scanning `&page_dict_ids` once per page flush with exact NaN occurrence counting only when a float page actually contains NaNs (−25.1% on `write_string_dict_zstd`, −14.3% on `arrow_write_string_view_zstd3`).
  - **Pre-downcast nested Dremel extraction + SWAR `RleEncoder::push_slice_u8` + chunked nested/flat `ColumnWriter` loops:** Eliminated per-row `downcast_ref`, per-row `def_level_encoder.push`, and per-row `should_flush_page()` (−50.3% on `arrow_write_nested_list_struct_zstd3`, swinging from 0.72× to **1.44×** faster than `arrow-rs`).
  - **Zero-copy `ArrowWriter` `RowGroupSink` flush + zero-staging V1 plaintext framing + `Zstd` `CCtx` reset guard + `ByteView` stack `[&[u8]; 16]` fast path.**
  - **Encoder kernels:** 4×4/8×8 register-blocked `BYTE_STREAM_SPLIT` transposes, single-pass `DELTA_BINARY_PACKED` block computation + stack `pack_miniblock_u32/u64` (−16.3% on `write_i64_delta_zstd`), and branch-and-bound `ALP` sampling + hoisted vector scratch (−43.5% on `write_f64_telemetry_zstd/parkay_compact_alp`).
- **Pruned after measurement (rejected):**
  - **Dedicated `zstd_probe: Option<CCtx>` in `Compressors`:** Regressed `arrow_write_numeric_zstd3` by **+10.5%** because per-file writers allocated/freed two `CCtx` instances instead of one. Replaced by guarding `ResetDirective::SessionAndParameters` to `*last_level >= 10 && target_level < *last_level` on the single `CCtx`.
  - **Manual 4-way unroll of integer slice stats (`update_slice_i32/u32/i64/u64`):** Regressed `write_i64_plain_uncompressed` by **+8.7%** (+5.1 µs) by preventing LLVM NEON auto-vectorization; reverted to simple 1-variable loops (which also beat 4-way unroll on floats by ~6 µs).
- **Follow-up validation:** Measure full ClickBench / TPC-H end-to-end write throughput and compressed file sizes in `../columnar-bench`.

---

## Benchmark corpus (`crates/parkay/benches/writer.rs` & `crates/parkay-arrow/benches/arrow_write.rs`)

Built incrementally as Steps 11a–11e land:
1. **Step 11a:** `int32_plain`, `int64_plain`, `int32_lz4_raw`, `int32_zstd`, `int32_snappy`, `int32_nullable_half`, `int32_dict_low`, `int32_dict_medium_10k`, `int32_dict_high_fallback`, `string_plain_short`, `string_dict_short`, `string_dict_medium_15k`, `string_view_dict`, `decimal16_plain`.
2. **Step 11b:** Same entries with stats + `ColumnIndex`/`OffsetIndex` + Bloom filter enabled (measuring marginal overhead of each).
3. **Step 11c:** `int64_delta_monotonic`, `double_alp_timeseries`, `double_alp_mixed_fallback`, `double_bss_random`, `string_delta_urls`, `bool_rle`, `bytes_incompressible_zstd_v2`, and `auto_mixed_table` (measuring both MiB/s and compressed size ratio vs `arrow-rs`).
4. **Step 11d:** `optional_struct`, `list_int32`, `list_string`, `nested_list_struct`.
5. **Step 11e:** End-to-end Arrow `RecordBatch` write (flat, `Utf8View`, `DictionaryArray`, nested, 200-column wide table, sequential vs parallel columns) and DataFusion `COPY TO` / `INSERT INTO` benchmarks.
