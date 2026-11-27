# Performance sketches and measurement logs

This directory holds pre-implementation performance sketches, crate evaluations, and measurement logs.

## Current harness (8-entry corpus)

The benchmark harness uses the 8-entry corpus in `bench-support/src/corpus.rs`
(`small`, `medium`, `many_row_groups`, `wide`, `very_wide`, `nested`, `legacy`,
`many_files`) with `benches/metadata.rs` and `benches/thrift.rs`. No static
numbers for the current corpus are committed here yet; generate fresh measurements
on your machine with:

```sh
cargo xtask bench --reference                         # arrow-rs & scan floors (metadata)
cargo xtask bench --save baseline                     # parkay metadata suite
cargo xtask report baseline --markdown                # markdown table with reference ratios
cargo xtask bench --bench thrift --reference          # arrow-rs & scan floors (thrift)
cargo xtask bench --bench thrift --save thrift-base   # parkay thrift skip suite
cargo run --release --example metadata_memory         # retained heap footprint
cargo run --release --example footer_stats            # corpus footer shape & field counts
```

Column reads have their own corpus, written in memory when a benchmark starts
(`bench-support/src/columns.rs`), and their own target:

```sh
cargo xtask bench --bench column --reference          # arrow-rs & the copy floor (column)
cargo xtask bench --bench column --save column-base   # parkay column reads
```

## Measurement logs (current corpus)

- [`data-page-encodings.md`](data-page-encodings.md) — What `Request::with_data_page_encodings` costs, why it is a request of its own, and the decoder's fast path.
- [`column-read.md`](column-read.md) — Reading a column chunk: the cost sketch written before the code (page framing, decompression, levels, values), then the measurements of each piece as it is built. So far: required PLAIN values, uncompressed (at the copy floor) and compressed with Snappy, Zstd, and LZ4 raw (at the codecs' floors).

## Crate evaluations

- [`dependencies.md`](dependencies.md) — Benchmark-backed hot-path crate choices (`zstd`, `snap`, `lzzzz`, `simdutf8`, `foldhash`/`hashbrown`, `crc32fast`, plus `fearless_simd` if explicit SIMD is ever needed) so later phases don't repeat crate selection.

## Historical logs (pre-corpus-refactor)

All three logs below predate the 8-entry corpus refactor (they used the earlier
6-fixture suite and older workload names) and are kept for the design decisions
and microarchitectural lessons they recorded:

- [`thrift-skip.md`](thrift-skip.md) — Thrift `CompactReader::skip` optimization log, rejected ideas, `xctrace` issue-slot breakdown, and `skip_marking` cost.
- [`footer-ownership.md`](footer-ownership.md) — Why `open()` copies the footer into exact-size owned storage rather than taking caller ownership.
- [`open.md`](open.md) — M2 open-path sketch, chunk-template speedup measurements, extraction tuning, and retained-memory check.
