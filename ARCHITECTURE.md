# Architecture

Module boundaries and repo-wide invariants.

> **Other docs:** vision, roadmap & big decisions in [`docs/design.md`](docs/design.md) · subsystem rationales in [`docs/subsystems/`](docs/subsystems/) · workflow & coding rules in [`AGENTS.md`](AGENTS.md) · measurements & crate evals in [`docs/perf/`](docs/perf/).

## Boundaries

`parkay` is the only default workspace member, so plain `cargo` commands target it alone.

| Path | Visibility / scope | Boundary rule |
|---|---|---|
| `src/limits.rs` | `pub` | Caller-configured bounds (`Limits`) with explicit defaults. |
| `src/metadata/` | `pub` | Sans-I/O file opening and chunk-fact extraction. Top-level files hold no Thrift; see `src/metadata/mod.rs` and [`docs/subsystems/metadata.md`](docs/subsystems/metadata.md). |
| `src/column/` | `pub` | Sans-I/O reading of one column chunk into caller-owned byte buffers in Arrow's physical layout. Holds all decode branching, and starts no threads. A chunk's stored form and output form (and any conversion between them, such as `INT96` to nanoseconds or a decimal to a 16- or 32-byte integer), are chosen once in `Chunk::new`; kernels never see a logical type. A page's encoding is held to the chunk's values once, when its header is parsed (`framing.rs`), so no decode step can be handed values its encoding does not hold. A page is made ready once (`prepare.rs`) and its rows decoded with one `match` a step on its encoding (`page.rs`); each value encoding keeps its step, skip, and end-of-page check in a file of its own. Imports `metadata` for the format's types, `page` for framing, and `kernel` for pure slice decode kernels; see [`docs/subsystems/columns.md`](docs/subsystems/columns.md). |
| `src/page/` | `pub(crate)` | Page framing: the `PageHeader` decoder (`page/wire/`, built on `thrift` as `metadata/wire/` is), the checks of what a header claims, and the one interface over the decompression crates (`page/codec.rs`). `Codecs` and its error types are re-exported from `column`; framing internals are exposed (`#[doc(hidden)]`) via the unstable `internals` feature for fuzzing. |
| `src/kernel/` | `pub(crate)` | Pure-scalar decode kernels over byte slices (`#![deny(unsafe_code)]`), allocating nothing but the caller's reused buffer of a `DELTA_BYTE_ARRAY` section's previous value: 1-bit (definition levels and `RLE` booleans) and `0..=32`-bit RLE/bit-packed hybrid decoders, group bit-unpacking into `u32` and `u64`, the `DELTA_BINARY_PACKED` decoder, the `ALP` floating-point decoder (`FLOAT`/`DOUBLE` FOR + bit-packing + exact two-step IEEE-754 decimal scaling + raw-bit exception patching), `BYTE_STREAM_SPLIT` decoding at a constant or run-time width, Arrow bitmap fills and shifted bit copies (validity and `BOOLEAN` values), dense-to-row spreading of fixed-width values (`[[u8; W]]` for a constant width, a run-time width otherwise) and of one-bit values (a bit deposit), PLAIN `BYTE_ARRAY` decoding/skipping/UTF-8 validation (`simdutf8`), `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY` section decoders (`Copy` cursors over a section, as the `DELTA_BINARY_PACKED` decoder is over a stream: bulk lengths and one copy of value bytes; prefix/suffix reconstruction and skips that rebuild only their last value; for byte arrays, `FIXED_LEN_BYTE_ARRAY`, and decimals), power-of-two dictionary gather at a constant or run-time width (including fixed 32-byte short-string slots), narrow dictionary codes (`u8`/`u16`/`u32`), and value conversions (`INT96` to nanoseconds, big-endian decimals to 16- or 32-byte little-endian integers). Imports nothing else from `parkay`. Exposed (`#[doc(hidden)]`) via the unstable `internals` feature for benches/fuzz. |
| `tests/integration/` | dev-only | Tests through the public API alone, on files written by arrow-rs and compared with what arrow-rs reads back. |
| `src/thrift/` | `pub(crate)` | Zero-alloc compact-protocol reader. Imports nothing else from `parkay`. Exposed (`#[doc(hidden)]`) via the unstable `internals` feature for benches/fuzz; error types re-exported from `metadata`. See [`docs/subsystems/thrift.md`](docs/subsystems/thrift.md). |
| `xtask/` | dev-only | Rust task runner (`cargo xtask help`); see [`.claude/skills/benchmarking/SKILL.md`](.claude/skills/benchmarking/SKILL.md). |
| `bench-support/` | dev-only | Benchmark corpora (footers in `corpus.rs`, column files in `columns.rs`), fixture loaders, and arrow-rs Thrift reference copy. Exempt from `parkay`'s lint set. |
| `fuzz/` | separate workspace | Nightly `cargo-fuzz` targets (`fuzz/fuzz_targets/`), run via `cargo xtask fuzz`. Builds optimized with `debug_assert!` and overflow checks on. |

## Pinned references

- **Format spec:** `format/parquet.thrift` is a verbatim copy of `apache-parquet-format-2.14.0` (reference only; not code-generated).
- **Fixtures:** `testdata/parquet-testing` is a pinned submodule (`git submodule update --init`), resolved via `env!("CARGO_MANIFEST_DIR")`.

## Repo-wide invariants

Subsystem-specific invariants live in [`docs/subsystems/`](docs/subsystems/). Every change across `src/` must preserve:

- **Sans-I/O core:** No I/O and no thread spawning anywhere in `src/`.
- **Untrusted input never panics:** Corrupt input returns `Err`, never a panic or UB.
- **Bounded work:** Every loop over input consumes ≥ 1 byte per iteration or counts against a checked bound.
- **Permitted recursion (exhaustive list):** Thrift skipping (`src/thrift/`, bounded by `SKIP_DEPTH_MAX = 64`), plus `walk` in `benches/thrift.rs` (`SKIP_DEPTH_MAX`). Everything else—including schema building (`Limits::schema_depth_max`)—is iterative.
- **Ecosystem tolerance:** Accept real-world legacy quirks when doing so costs no performance and preserves the design; reject everything else malformed.
