# Performance sketches and measurement logs

This directory holds pre-implementation performance sketches, crate evaluations, and measurement logs.

## Current harness (8-entry corpus)

The benchmark harness uses the 8-entry corpus in `bench-support/src/corpus.rs`
(`small`, `medium`, `many_row_groups`, `wide`, `very_wide`, `nested`, `legacy`,
`many_files`) with `crates/parkay/benches/metadata.rs` and `crates/parkay/benches/thrift.rs`. No static
numbers for the current corpus are committed here yet; generate fresh measurements
on your machine with:

```sh
cargo xtask bench --reference                         # arrow-rs & scan floors (metadata)
cargo xtask bench --save baseline                     # parkay metadata suite
cargo xtask report baseline --markdown                # markdown table with reference ratios
cargo xtask bench --bench thrift --reference          # arrow-rs & scan floors (thrift)
cargo xtask bench --bench thrift --save thrift-base   # parkay thrift skip suite
cargo run --release --example metadata_memory         # retained heap footprint
cargo run --release --features internals --example footer_stats  # corpus footer shape & field counts
```

Column reads have their own corpus, written in memory when a benchmark starts
(`bench-support/src/columns.rs`), and their own target:

```sh
cargo xtask bench --bench column --reference          # arrow-rs & the copy floor (column)
cargo xtask bench --bench column --save column-base   # parkay column reads
```

Pruning and filtered scans use `crates/parkay/benches/pruning.rs` (Step 5a index/Bloom decoding, Step 5b `read_selected`/`filter`, and 5-column E2E filtered scan): `cargo xtask bench --bench pruning`. End-to-end Arrow reads use `crates/parkay-arrow/benches/arrow_read.rs`.

## End-to-end analytical benchmarks (`../columnar-bench`)

Large multi-GB analytical benchmarks (**ClickBench**, **TPC-H SF=10**, **SearchBench**, and **Blockchain** on Apache DataFusion) live in the sibling `../columnar-bench` repository rather than in this repo. Parkay vs. `arrow-rs` DataFusion runs are driven by `../columnar-bench/experiments/parquet-encodings/` (whose `runner/` links `parkay`, `parkay-arrow`, and `parkay-datafusion` by local path and writes results under `../columnar-bench/results/experiments/parquet-encodings/`). Use `columnar-bench` (locally or via `spotbench`) for all large-scale end-to-end validation.

## Time per case in paired rounds (2026-11-29)

`--against` rounds warm up for 1 s and measure for 3 s per case, not Criterion's default 3 s and 5 s. A paired verdict comes from the median `b/a` over the rounds and a sign test, so precision within one round buys little, and the shorter times halve a run.

Checked by pairing one tree against itself over 6 rounds at each setting (`--bench column`, entries `int32`, `int32_lz4_raw`, `int32_nullable_half`, `byte_array_short`, `int32_dict_pow2`, workloads `read` and `skip`; runs `aa-full` and `aa-quick`). Any difference is noise.

| | 3 s + 5 s (`aa-full`) | 1 s + 3 s (`aa-quick`) |
|---|---|---|
| Time per process (14 cases) | 144.1–148.2 s | 71.2–72.6 s |
| Verdicts | 0 faster, 0 slower, 9 `~` | 0 faster, 0 slower, 9 `~` |
| Largest `read` change | +0.3% (`int32_lz4_raw`) | -0.2% (`int32_lz4_raw`) |
| Largest `skip` change | -0.2% | +1.0% (`int32_nullable_half`) |
| `read` round half-range | 0.1%–2.4% | 0.1%–0.7% |
| `skip` round half-range | 0.5%–0.8% | 0.5%–1.9% |

Reads of milliseconds are as steady at the shorter times. Skips of tens of microseconds spread a little more (up to ±1.9% against ±0.8%), still with no false verdict; a claimed skip change under about 2% deserves more rounds (`--rounds`).

## Measurement logs (current corpus)

- [`data-page-encodings.md`](data-page-encodings.md) — What `Request::with_data_page_encodings` costs, why it is a request of its own, and the decoder's fast path.
- [`column-read.md`](column-read.md) — Reading a column chunk: the cost sketch written before the code (page framing, decompression, levels, values), then the measurements of each piece as it was built through Step 4b (flat types, codecs, checksums, dictionaries, numeric/string/ALP encodings, optional structs, repeated lists/maps, the stack staging buffer alignment audit, and the pre-4b `src/column/` cleanup).
- [`arrow.md`](arrow.md) — End-to-end `parkay-arrow` measurements and zero-copy boundary cost model.
- [`fusion-experiment.md`](fusion-experiment.md) — Step 9 fusion experiment: profiling the Step 2 slice, paired A/B results on Graviton4 for fused 1-bit RLE + PLAIN spread (rejected), fused RLE bit-unpack + dictionary gather / narrow-code emit (kept on dense path: -7.0% to -52.9%), and `spread_branchless` scalar tail cleanup (kept).
- [`writer.md`](writer.md) — Writing a Parquet file: cost sketch (layout, memory budget, CPU floors, per-stage expectations) and before/after Criterion benchmarks vs `arrow-rs` 60.2 (`writer` and `arrow_write`, plus kept/pruned optimizations).

## Crate evaluations

- [`dependencies.md`](dependencies.md) — Benchmark-backed hot-path crate choices (`zstd`, `snap`, `lzzzz`, `simdutf8`, `foldhash`/`hashbrown`, `crc32fast`, plus `fearless_simd` if explicit SIMD is ever needed) so later phases don't repeat crate selection.

## Historical logs (pre-corpus-refactor)

All three logs below predate the 8-entry corpus refactor (they used the earlier
6-fixture suite and older workload names) and are kept for the design decisions
and microarchitectural lessons they recorded:

- [`thrift-skip.md`](thrift-skip.md) — Thrift `CompactReader::skip` optimization log, rejected ideas, `xctrace` issue-slot breakdown, and `skip_marking` cost.
- [`footer-ownership.md`](footer-ownership.md) — Why `open()` copies the footer into exact-size owned storage rather than taking caller ownership.
- [`open.md`](open.md) — M2 open-path sketch, chunk-template speedup measurements, extraction tuning, and retained-memory check.
