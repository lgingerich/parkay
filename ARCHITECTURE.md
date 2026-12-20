# Architecture

Module boundaries and repo-wide invariants.

> **Other docs:** vision, roadmap & big decisions in [`docs/design.md`](docs/design.md) · subsystem rationales in [`docs/subsystems/`](docs/subsystems/) · workflow & coding rules in [`AGENTS.md`](AGENTS.md) · measurements & crate evals in [`docs/perf/`](docs/perf/).

## Boundaries

`crates/parkay`, `crates/parkay-arrow`, and `crates/parkay-datafusion` are the default workspace members, so plain `cargo` commands target the publishable library crates without building dev tooling (`bench-support`, `xtask`).

`crates/parkay/src/` is organized as a strict four-layer acyclic DAG separating **Common** format mechanics (Layers 0–2) from **Read** (`read/`) and **Write** (`write/`, planned) at Layer 3:

- **Layer 0 (Common — vocabulary & errors):** `types.rs`, `limits.rs`, `errors/` (re-exporting `ThriftError` / `VarintTarget` from `thrift/`).
- **Layer 1 (Common — format-agnostic primitives & wire protocol):** `primitives/`, `thrift/`, `variant/`, `crypto/` (behind the optional `encryption` feature). None imports anything from higher layers.
- **Layer 2 (Common — shared Parquet format structures, page framing, & pure encodings):** `schema/`, `order.rs`, `convert.rs`, `index/`, `page/`, `encoding/`. May import Layers 0–1 (and `index/` may import `order.rs`); none imports `read/` or `write/`.
- **Layer 3 (Read — `read/`):** `read/metadata/`, `read/pruning/`, `read/column/`. Composes Layers 0–2; `read/pruning/` consumes `read/metadata/`'s public API only, and `read/column/` consumes `read/metadata/` and `read/pruning/` through their public APIs. Never imports `write/`.
- **Layer 3 (Write — `write/`, Step 11):** Isolated from `read/`; composes Layers 0–2 only.

`cargo xtask check` enforces the allowed imports per layer unconditionally across `parkay`, `parkay-arrow`, and `parkay-datafusion` (`CRATE_SPECS` in `xtask/src/layers.rs`, including that encodings do not import sibling encodings beyond spec compositions, `common` never imports `read` or `write`, and `read` and `write` never import each other).

| Path | Visibility / scope | Boundary rule |
|---|---|---|
| `src/types.rs` | `pub` | Format-wide `#[non_exhaustive]` Parquet enums and bitmasks (`PhysicalType`, `LogicalType`, `Repetition`, `CompressionCodec`, `Encoding`, `Encodings`, `ColumnOrder`, `BoundaryOrder`, `TimeUnit`, `EdgeInterpolationAlgorithm`, plus internal `PageType`). |
| `src/limits.rs` | `pub` | Caller-configured bounds (`Limits`: `footer_size_max`, `schema_depth_max`, `page_header_size_max`, `page_size_max`, `compressed_page_size_max`, `page_index_size_max`, and `bloom_filter_size_max`) with explicit defaults. Re-exported at crate root. |
| `src/errors/` | `pub` | Public-only Layer 0 error hierarchy organized by subsystem (`metadata.rs`, `page.rs`, `encoding.rs`, `column.rs`, `pruning.rs`, `crypto.rs`, `variant.rs`), flatly re-exported from `mod.rs` alongside `ThriftError` / `VarintTarget` from `thrift/`. Subsystem modules re-export the errors relevant to their APIs; `ReadError::Page { offset, source: PageReadError }` wraps page-scoped errors once; internal-only wire decode errors live in `src/encoding/mod.rs`. |
| `src/primitives/` | `pub(crate)` | Format-agnostic bit/byte data primitives (`#![deny(unsafe_code)]`, zero allocations, `std` + `fearless_simd` only): canonical ULEB128/zigzag varint (`varint.rs`), table-driven `fearless_simd` LSB bit-unpacking (`bitpack/`), bitmap fills/copies/selection (`bitmap/`), IEEE 754 `Float16` ordering (`float16.rs`), fixed-width/bit/offset spreading (`spread.rs`), and unaligned fixed-block byte copies (`bytes.rs`). Imports nothing else from `parkay`. |
| `src/thrift/` | `pub(crate)` | Zero-alloc compact-protocol reader (`reader.rs`, `skip.rs`, `marks.rs`, `wire.rs`, `errors.rs`) and future writer. Imports nothing else from `parkay` but `primitives::varint`. Exposed (`#[doc(hidden)]`) via the unstable `internals` feature for benches/fuzz. See [`docs/subsystems/thrift.md`](docs/subsystems/thrift.md). |
| `src/crypto/` | `pub` (`encryption` feature) | Parquet Modular Encryption primitives (`#![deny(unsafe_code)]`, RustCrypto `aes-gcm`/`ctr`/`aes`): `AesKey`, `CipherMode`, `FileDecryptionProperties`, `KeyRetriever`, `FileAad`/`ModuleType`, `ColumnDecryptor`, and `Copy` `CryptoError`. Imports Layer 0 only. |
| `src/variant/` | `pub` | Parquet binary Variant v1 decoder, validator, and canonical encoder (`#![deny(unsafe_code)]`, bounded depth `VARIANT_DEPTH_MAX = 128`, zero-copy `VariantMetadata`/`Variant`/`VariantValue`/`VariantObject`/`VariantArray`, plus `OwnedVariant`/`VariantBuilder`). Imports Layer 0 `VariantError` only. |
| `src/schema/` | `pub` | Shared Parquet schema tree (`Schema`, `Node` with semantic `PartialEq`) and `SchemaElement` Thrift wire codec (`schema/wire.rs`). Layer 2 Common; never imports `read/` or `write/`. |
| `src/order.rs` | `pub(crate)` | Canonical Parquet value orderings (`ValueOrder`, `resolve_modern_order`, `resolve_type_defined_order`, `resolve_deprecated_order`, `cmp_int96_timestamp`, `cmp_signed_be_decimal`) shared between reader pruning and writer statistics / `ColumnIndex`. |
| `src/convert.rs` | `pub(crate)` | Pure leaf physical ↔ Arrow byte conversions (`INT96` nanoseconds, `Decimal128`/`Decimal256` big-endian ↔ little-endian helpers) shared between reader and writer. |
| `src/index/` | `pub` | Shared Parquet page-index (`OffsetIndex`, `PageLocation`, `ColumnIndex` with flat-slab min/max storage) and zero-copy Split-Block Bloom Filter (`BloomFilterHeader`, `BloomFilter`) wire codecs. Layer 2 Common; never imports `read/` or `write/`. |
| `src/page/` | `pub(crate)` | Page framing (`PageError` only): `PageHeader` wire codec (`page/wire.rs`), parsed header types & V2 validation (`page/header.rs`), `page_frame` enforcing `Limits` (`page/mod.rs`), V1/V2 CRC-32 + decompression + body framing (`page/body.rs`), and the one interface over compression crates (`page/codec/{mod,gzip,hadoop,lz4,lzo,brotli}.rs`). `Codecs` is re-exported from `read::column`; framing internals are exposed (`#[doc(hidden)]`) via `internals` for fuzzing. |
| `src/encoding/` | `pub(crate)` | Pure Parquet wire codecs over byte slices (`#![deny(unsafe_code)]`, zero Arrow knowledge, zero `simdutf8`, zero steady-state allocations): `mod.rs`, `rle/`, `plain.rs`, `byte_stream_split.rs`, `delta_binary_packed.rs`, `delta_length_byte_array.rs`, `delta_byte_array/`, and `alp.rs`. Built on `primitives/`, `types`, and wire-level encoding errors only. |
| `src/read/metadata/` | `pub` | Sans-I/O file opening and chunk-fact extraction (`Metadata`, `FooterBuffer`, `ChunkTargets` / `ChunkFacts`, `Request`, `open`, `open_encrypted`, page-index and Bloom-filter location extraction). See [`docs/subsystems/metadata.md`](docs/subsystems/metadata.md). |
| `src/read/pruning/` | `pub` | Single-column row-group, page-index, and Bloom-filter pruning (`ColumnPruner`, `Predicate`, `Value`, `FloatOrder`, `PruneResult`, `PageSelection`, `can_trust_statistics_bounds`) under fail-closed statistics trust rules. Consumes `schema`, `index`, `order`, and `read::metadata` public APIs only. See [`docs/subsystems/pruning.md`](docs/subsystems/pruning.md). |
| `src/read/column/` | `pub` | Thin sans-I/O orchestration of one column chunk (flat, inside optional structs, or repeated lists/maps) into caller-owned byte buffers in Arrow's physical layout (`ColumnReader`, `Chunk`, `ColumnOutput`, `AncestorOutput`, `RowSelection`, `ReadOptions`, `Codecs`, `ViewBuffer`, etc.). Consumes Layers 0–2 and `read::{metadata,pruning}` public APIs only; starts no threads. See [`docs/subsystems/columns.md`](docs/subsystems/columns.md). |
| `crates/parkay/tests/integration/` | dev-only | Black-box tests through the public API alone: arrow-rs round-trip & oracle suites (`columns/`, `metadata/`, `pruning/`), plus hand-built raw-page edge-case and error-path suites (`raw_pages/`). |
| `crates/parkay-arrow/` | `pub` crate | Zero-copy Apache Arrow adapter layered over `parkay`'s public API, organized into Common (`error.rs`, `variant.rs`, `schema/ipc.rs`) and `read/` (`read/schema/`, `read/array/`, `read/decoder/`, `read/filter/`, `read/reader/`, `read/async_reader/`, `read/selection.rs`, `read/metrics.rs`, and `read/unchecked.rs` isolating the crate's sole `unsafe` calls around Arrow read array constructors with O(1) structural asserts and debug `ArrayData::validate_full()` checks). Zero runtime dependency on `arrow-rs`'s `parquet` crate. |
| `crates/parkay-datafusion/` | `pub` crate | Apache DataFusion 56 integration layered over `parkay` and `parkay-arrow`, organized into Common (`options.rs`), `read/` (`source.rs`, `reader.rs`, `cache.rs`, `stats.rs`, `coercion.rs`, `projection.rs`, `pruning.rs`, `access_plan.rs`, `virtual_column.rs`, `metrics.rs`, `filter.rs`, `morsel.rs`), and top-level orchestrators (`format.rs`, `table.rs`). Zero `unsafe` and zero runtime dependency on `arrow-rs`'s `parquet` crate. |
| `xtask/` | dev-only | Rust task runner (`cargo xtask help`); see [`.claude/skills/benchmarking/SKILL.md`](.claude/skills/benchmarking/SKILL.md). |
| `bench-support/` | dev-only | Benchmark corpora (footers in `corpus.rs`, column files in `columns.rs`), fixture loaders, and arrow-rs Thrift reference copy. Shares `[workspace.lints]` (exempt only from library-only lints on `crates/parkay/src/lib.rs`). |
| `fuzz/` | separate workspace | Nightly `cargo-fuzz` targets (`fuzz/fuzz_targets/`), run via `cargo xtask fuzz`. Builds optimized with `debug_assert!` and overflow checks on. |

## Pinned references

- **Format spec:** `format/parquet.thrift` is a verbatim copy of `apache-parquet-format-2.14.0` (reference only; not code-generated).
- **Fixtures:** `testdata/parquet-testing` is a pinned submodule (`git submodule update --init`), resolved via `env!("CARGO_MANIFEST_DIR")`.

## Repo-wide invariants

Subsystem-specific invariants live in [`docs/subsystems/`](docs/subsystems/). Every change across `src/` must preserve:

- **Sans-I/O core:** No I/O and no thread spawning anywhere in `crates/parkay/src/`. File/memory/async I/O lives only in `crates/parkay-arrow/src/read/{reader,async_reader}/` above sans-I/O `decoder/` and `filter/`.
- **Untrusted input never panics:** Corrupt input returns `Err`, never a panic or UB.
- **Bounded work:** Every loop over input consumes ≥ 1 byte per iteration or counts against a checked bound.
- **Permitted recursion (exhaustive list):** Thrift skipping (`crates/parkay/src/thrift/`, bounded by `SKIP_DEPTH_MAX = 64`), `walk` in `crates/parkay/benches/thrift.rs` (`SKIP_DEPTH_MAX`), binary Variant validation/comparison/encoding and shredded reconstruction (`crates/parkay/src/variant/` and `crates/parkay-arrow/src/variant.rs`, bounded by `VARIANT_DEPTH_MAX = 128`), Arrow schema/container tree walks in `crates/parkay-arrow/src/read/{schema/,array/assemble.rs}` (bounded by `SCHEMA_DEPTH_MAX = 256`, matching Parquet's `u8` level ceiling), and DataFusion nested schema coercion/nullability widening in `crates/parkay-datafusion/src/{read/coercion.rs,format.rs}` (bounded by `COERCION_DEPTH_MAX = 256` and `SCHEMA_WIDEN_DEPTH_MAX = 256`). Everything else—including Parquet schema building (`Limits::schema_depth_max`)—is iterative.
- **Ecosystem tolerance:** Accept real-world legacy quirks when doing so costs no performance and preserves the design; reject everything else malformed.
