# Architecture

Module boundaries and repo-wide invariants.

> **Other docs:** vision, roadmap & big decisions in [`docs/design.md`](docs/design.md) · subsystem rationales in [`docs/subsystems/`](docs/subsystems/) · workflow & coding rules in [`AGENTS.md`](AGENTS.md) · measurements & crate evals in [`docs/perf/`](docs/perf/).

## Boundaries

`parkay` is the only default workspace member, so plain `cargo` commands target it alone.

`src/` is organized as a strict four-layer acyclic DAG:

- **Layer 0 (vocabulary & errors):** `types.rs`, `limits.rs`, `errors/` (re-exporting `ThriftError` / `VarintTarget` from `thrift/`).
- **Layer 1 (format-agnostic primitives & wire protocol):** `primitives/`, `thrift/`. Neither imports anything from higher layers.
- **Layer 2 (Parquet page & encoding mechanics):** `page/`, `encoding/`. May import Layers 0–1; neither imports `metadata/` or `column/`.
- **Layer 3 (public sans-I/O subsystems):** `metadata/`, `column/`. Composes Layers 0–2; `column/` consumes `metadata/`'s public API only.

`cargo xtask check` enforces the allowed imports per layer unconditionally (`RULES` in `xtask/src/layers.rs`, including that encodings do not import sibling encodings beyond spec compositions; `KNOWN_VIOLATIONS` is empty).

| Path | Visibility / scope | Boundary rule |
|---|---|---|
| `src/types.rs` | `pub` | Format-wide `#[non_exhaustive]` Parquet enums and bitmasks (`PhysicalType`, `LogicalType`, `Repetition`, `CompressionCodec`, `Encoding`, `Encodings`, `ColumnOrder`, `TimeUnit`, plus internal `PageType`). Re-exported from `metadata`. |
| `src/limits.rs` | `pub` | Caller-configured bounds (`Limits`: `footer_size_max`, `schema_depth_max`, `page_header_size_max`, `page_size_max`, and `compressed_page_size_max`) with explicit defaults. Re-exported at crate root. |
| `src/errors/` | `pub` | Public-only Layer 0 error hierarchy organized by subsystem (`metadata.rs`: `FooterError`, `OpenError`, `ExtractError`, `Structure`, `SchemaProblem`, `FooterUnsupported`; `page.rs`: `PageError`, `PageStructure`; `encoding.rs`: `RleError`, `DeltaError`, `DeltaByteArrayError`, `AlpError`; `column.rs`: `ChunkError`, `PageReadError`, `ReadError`, `Unsupported`), flatly re-exported from `mod.rs` alongside `ThriftError` / `VarintTarget` from `thrift/`. Subsystem modules re-export the errors relevant to their APIs; `ReadError::Page { offset, source: PageReadError }` wraps page-scoped errors once; internal-only wire decode errors live in `src/encoding/mod.rs`. |
| `src/primitives/` | `pub(crate)` | Format-agnostic bit/byte data primitives (`#![deny(unsafe_code)]`, zero allocations): the canonical ULEB128/zigzag varint decoder (`varint.rs`, with an 8-byte `u64` word fast path shared by Thrift, RLE, and `DELTA_BINARY_PACKED`), LSB bit-unpacking (`bitpack.rs`, `u8`/`u32`/`u64` over one group loop and one padded-group path), bitmap fills/copies over one borrow-free `BitCursor` engine, SWAR `bytes_ge_mask_64`, `compress_bits`, `select_bit`, and `BitMaskSlice` (`bitmap.rs`), fixed-width/bit/offset spreading (`spread.rs`), and unaligned fixed-block byte copies (`bytes.rs`). Imports nothing else from `parkay`. |
| `src/thrift/` | `pub(crate)` | Zero-alloc compact-protocol reader (`reader.rs`, `varint.rs`, `skip.rs`, `marks.rs`, `wire.rs` with shared `Seen` field-tracking helpers and the `decode_struct!` macro, `errors.rs`). Imports nothing else from `parkay` but `primitives::varint`. Exposed (`#[doc(hidden)]`) via the unstable `internals` feature for benches/fuzz; error types re-exported from `errors` and `metadata`. See [`docs/subsystems/thrift.md`](docs/subsystems/thrift.md). |
| `src/page/` | `pub(crate)` | Page framing (`PageError` only): the `PageHeader` decoder (`page/wire.rs`, built on `thrift`), parsed header types and chunk-independent V2 header validation (`page/header.rs`), `page_frame` enforcing `Limits::{page_header_size_max, page_size_max, compressed_page_size_max}` (`page/mod.rs`), V1/V2 page-body CRC-32 verification, decompression, and checked raw `(repetition_levels, definition_levels, values)` section framing (`page/body.rs`, including checked `frame_v2_body` and leaving encoding-specific sub-headers to `column/page/values/`), and the one interface over the decompression crates (`page/codec/{mod,gzip,lz4,brotli}.rs`). `Codecs` is re-exported from `column`; framing internals are exposed (`#[doc(hidden)]`) via the unstable `internals` feature for fuzzing. |
| `src/encoding/` | `pub(crate)` | Pure Parquet wire decoders over byte slices (`#![deny(unsafe_code)]`, zero Arrow knowledge, zero `simdutf8`, zero steady-state allocations): `mod.rs` (`ValueWidth`, `ByteArrayTruncated`, `DeltaValuesError`, length helpers), `rle/` (shared `core.rs` run-header parser and run/span helpers under thin 1-bit, `2..=8`-bit, and `0..=32`-bit front ends with flat explicit state `lane`/`buffered_count` plus deprecated V1 MSB `BIT_PACKED`, returning raw runs and symbols with no notion of what a level means), `plain.rs` (raw PLAIN slicing/skipping), `byte_stream_split.rs` (dense/spread stream interleaving), `delta_binary_packed.rs` (`DeltaDecoder`), `delta_length_byte_array.rs` (`DeltaLengthByteArrayDecoder`), `delta_byte_array/` (`mod.rs`, `fixed.rs`, pure prefix/suffix stream & fixed-width decoding), and `alp.rs` (`AlpDecoder`, `FLOAT`/`DOUBLE` FOR + bit-packing + exact two-step IEEE-754 scaling + exception patching). Built on `primitives/`, `types`, and wire-level encoding errors only. |
| `src/metadata/` | `pub` | Sans-I/O file opening and chunk-fact extraction (`FooterBuffer` trimmed footer storage with offset-shifted errors, `ChunkTargets` for batched chunk decoding, and `Schema` with semantic `PartialEq`). Top-level files hold no Thrift; see `src/metadata/mod.rs` and [`docs/subsystems/metadata.md`](docs/subsystems/metadata.md). |
| `src/column/` | `pub` | Thin sans-I/O orchestration of one column chunk (flat, inside optional structs, or repeated lists/maps) into caller-owned byte buffers in Arrow's physical layout (`batch.rs` for `BatchTarget` caller-buffer validation, per-step slicing, and commit; `chunk.rs` with `Chunk`, `ValuesLayout`, `ChunkPlan`, and private `ValueForm`; `layout/` for all Arrow physical-layout adapters — the per-step `ValuesTarget` and `Step`, nullable dense-block staging in `blocks.rs`, 32-bit offsets and `simdutf8` validation in `byte_array.rs`, `INT96`/decimal conversions with `ConvertedWidth` in `convert.rs`, power-of-two `DictionaryBuffer` with atomic `load_fixed`/gather/narrow codes in `dictionary.rs`; `levels/{mod,source}.rs` with `PageLevels`, `RepetitionLevels`, `LevelsTarget`, shared level-stream primitives, the sole writer of leaf and ancestor validity bits, and `OutputFull` level rewind; `repeated/{mod,block,walk,tests}.rs` for the bulk 64-entry repeated-column level-to-offset/validity walk; `options.rs`; `output.rs` including `AncestorOutput`, `OutputBuffer`, `OutputState`, and `AncestorState`; `page/` with header validation in `header.rs`, unified body preparation in `prepare.rs`, per-encoding values cursors—including encoding-specific sub-headers like the 1-byte dictionary `bit_width` and 4-byte `RLE` `BOOLEAN` length prefix—and the step dispatch in `values/`, and `ActivePage`, `PendingDictionary`, `ReaderBuffers`, and dictionary loading in `mod.rs`; `reader.rs` with `ensure_dictionary_ready` and cross-page chunk orchestration). Starts no threads. A chunk's stored form, output form, and conversion are chosen once in `Chunk::new`; encodings never see a logical type. A page's encoding is validated against the chunk once when its header is parsed (`page/header.rs`), body framing runs through the crate's `page/`, and entries decode with one `match` per step (`page/values/`) through `layout/` into `encoding/`. See [`docs/subsystems/columns.md`](docs/subsystems/columns.md). |
| `tests/integration/` | dev-only | Black-box tests through the public API alone: arrow-rs round-trip & oracle suites (`columns/`, `metadata/`), plus hand-built raw-page edge-case and error-path suites (`raw_pages/`). |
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
