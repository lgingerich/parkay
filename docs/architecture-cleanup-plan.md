# Architecture & Single-Canonical-Path Refactoring Plan

> **Status:** Complete — Phases 0–5 done (2026-12-04). The strict 4-layer DAG is enforced unconditionally by `cargo xtask check` (`KNOWN_VIOLATIONS` empty, 0 exceptions); `src/errors.rs` holds strictly public Layer 0 types; `src/page/body.rs` returns `PageError` only with raw `PageLayout`; `src/encoding/` has zero Arrow or `simdutf8` knowledge; `src/column/page.rs` is split into `src/column/page/` + `src/column/levels.rs` + `src/column/layout/`; full column benchmark gate vs `pre-refactor-apache` passes with 0 regressions > 2% (21 faster, 13 unchanged, 1 slower at +1.7%); all 7 fuzz targets pass 60 s runs.
> **Baseline:** `main` @ `01444dc` (post-Step 4a, 45 Rust source files in `src/`, 32,048 total lines: 23,851 prod + 8,197 unit tests).
> **Guiding principles:**
> 1. **Strict layered separation:** Lower layers must not know about higher layers. In particular, bit/byte primitives and Parquet wire encodings must know **nothing** about Arrow layouts, validity bitmaps, null spreading, 32-bit offsets, UTF-8 validation, page-level orchestration, or logical-type conversions.
> 2. **Single canonical path:** Every core mechanism (RLE hybrid decoding, bit writing, varint decoding, LSB bit-unpacking, nullable dense-block staging) has **one** authoritative implementation, with thin zero-cost specializations only where layout or throughput requires it.
> 3. **Zero performance or invariant regression:** Preserve `#![deny(unsafe_code)]`, sans-I/O, zero steady-state allocations, `ActivePage <= 184 B`, `PageLevels == 16 B`, and measured `cargo xtask bench` throughput at every phase.

---

## 1. Full-Codebase Architectural Audit (Current State)

Every file in `src/` was audited for import edges, layer responsibilities, and duplicated paths. Four subsystems are already structurally clean (`src/types.rs`, `src/limits.rs`, `src/thrift/`, `src/metadata/`), and `src/page/` has only one minor leak. Architectural drift is concentrated in **`src/primitives/`**, **`src/encoding/`**, **`src/column/page.rs`**, **`src/errors.rs`**, and the **lack of mechanical enforcement in `xtask/`**.

### 1.1 Layer-Boundary Violations (Lower Layers Knowing About Arrow & Higher Layers)

| # | Current Location | What Leaks Downward | Why It Violates Clean Layering |
|---|---|---|---|
| **L1** | `src/encoding/mod.rs` (509 lines) | `DecimalWidth`, `Conversion`, `ValueForm`, `ValuesDecode`, `CodesDecode`, `Target<'a>`, `Step`, `DenseByteArrays`, `RowValidity<'a>`, `PageRows`, `decode_byte_array_rows`, `check_header_value_count(&PageLevels)` | Layer 2 (`encoding/`) currently owns the **entire Arrow output-buffer and column-step orchestration vocabulary**, plus `PageLevels` awareness and Arrow UTF-8 validation. |
| **L2** | All 8 encoding decoders (`alp.rs`, `byte_stream_split.rs`, `delta_binary_packed.rs`, `delta_length_byte_array.rs`, `delta_byte_array/`, `dictionary.rs`, `plain.rs`, `rle.rs`) | Every encoding embeds a `*Cursor::begin(..., &PageLevels)` + `*Cursor::decode_step(..., RowValidity, Target) -> Step` shell, nullable spreading (`ValidityWindow`, `decode_dense_blocks`, `for_each_valid_run`), Arrow offset writing (`ByteArrayOutput`), and/or `DecimalWidth` conversion. | Mixes two orthogonal responsibilities in every file: **(a)** pure Parquet wire-format decoding vs. **(b)** Arrow batch materialization, null spreading, and page-step accounting. |
| **L3** | `src/encoding/rle.rs` (`LevelRleDecoder::walk_runs`, `PageLevels`, `RleBooleanCursor`) | `LevelRleDecoder::walk_runs` takes `leaf: &mut BitWriter<'_>` and `max_def: u8` and directly writes Arrow validity bitmaps inside Layer 2. `PageLevels` (page-level classification) also lives inside `encoding/rle.rs`. | RLE wire decoding should yield raw runs/planes, not write Arrow validity bitmaps or own page-level state (`PageLevels`). |
| **L4** | `src/encoding/plain.rs` (`ByteArrayOutput`, `spread_offsets_in_place`, `fill_offsets`, `validate_utf8_byte_arrays`) | Owns Arrow's 32-bit signed offset buffer layout (`ByteArrayOutput`) and `simdutf8` UTF-8 validation. `delta_length_byte_array.rs`, `delta_byte_array/variable.rs`, `dictionary.rs`, and `encoding/mod.rs` all reach sideways into `encoding::plain` for `ByteArrayOutput`. | Horizontal cross-encoding coupling caused by placing an Arrow output-buffer writer inside `plain.rs`. |
| **L5** | `src/encoding/convert.rs` (393 prod lines) + `delta_byte_array/decimal.rs` (120 prod lines) | `INT96 -> Arrow Timestamp(Nanosecond)` and big-endian `Decimal -> Arrow Decimal128 / Decimal256` live inside `src/encoding/`, imported by `plain.rs`, `byte_stream_split.rs`, `delta_length_byte_array.rs`, and `delta_byte_array/`. | Physical-to-Arrow representation conversion is a **Layer 3 Arrow-layout concern**, not a Parquet wire encoding. |
| **L6** | `src/encoding/dictionary.rs` (`DictionaryBuffer`, short-string slots, `gather_*`, `spread_codes`) | Stores **already-converted Arrow values** (e.g., `Decimal128`/`INT96`-as-ns) and directly gathers into Arrow `ByteArrayOutput` and Arrow code buffers (`CodeWidth`). | Only dictionary index RLE decoding belongs in Layer 2; Arrow-layout dictionary storage, conversion, and gather belong in Layer 3. |
| **L7** | `src/primitives/bitmap.rs` & `src/primitives/spread.rs` | `ValidityWindow`, `levels_ge_mask_64` / `levels_ge_mask_tail`, `decode_dense_blocks`, `decode_dense_bit_blocks`, `for_each_valid_run`. | `primitives/` is supposed to be format-agnostic Layer 1 bit/byte kernels, yet it contains Parquet level terminology (`levels_ge_mask_*`), Arrow validity terminology (`ValidityWindow`, `for_each_valid_run`), and 16 KiB stack-staging column-step drivers (`decode_dense_blocks`, `decode_dense_bit_blocks`). |
| **L8** | `src/page/body.rs` (121 lines) | Imports `crate::errors::DecodeError` (`DecodeError::LevelsInvalid`), and `PageLayout::values_start` is later mutated by `column/page.rs` to strip encoding-specific prefixes (dictionary `bit_width`, RLE boolean 4-byte length). | Layer 2 `page/` should return `PageError` only (never `DecodeError`) and model page framing cleanly without encoding-specific comments or mutations. |
| **L9** | `src/errors.rs` (1,079 lines) | Mixes public API errors with crate-internal plumbing errors (`ByteArrayTruncated`, `DecimalByteArrayError`, `DecodeError`). | Blurs Layer 0 public vocabulary with Layer 2/3 internal control flow. |
| **L10** | `xtask/src/check.rs` | `test_layout` only checks for stray `.rs` files in `tests/`. There is **zero automated import/layer boundary checking**. | `ARCHITECTURE.md` declares a strict acyclic layer DAG, but nothing mechanically prevents layer leaks or forbidden imports from creeping in. |

### 1.2 Duplicated Mechanics (Violating "Single Canonical Path")

| # | Mechanism | Current Duplicated Paths | Concrete Cost / Risk |
|---|---|---|---|
| **D1** | **Parquet RLE/bit-packed hybrid decoding** (`src/encoding/rle.rs`, 1,632 prod lines) | **3 separate decoders** for the exact same wire format: `BitRleDecoder` (1-bit), `LevelRleDecoder` (`2..=8`-bit), `RleDecoder` (`0..=32`-bit) — plus **2 separate run-header parsers** (`read_run_header_byte` vs. `read_run_header`) and 3 separate run-kind enums (`RunKind`, `MultiRunKind`, `GeneralRunKind`). | Bug fixes (like fastparquet zero-header padding or EOF bounds) must be applied in 3 places; Step 4b (repetition levels) would either bloat `LevelRleDecoder` further or add a 4th copy. |
| **D2** | **Bit-level writing & filling** (`src/primitives/bitmap.rs`, 572 prod lines) | **5 overlapping APIs**: `BitCursor` (borrow-free accumulator), `BitWriter<'a>` (wrapper around `BitCursor`), `write_word_bits` (opens a `BitWriter` for 1 word), `copy_bits` (opens a `BitWriter`), and `fill_bits` (separate hand-rolled byte-fill loop instead of `BitCursor::push_repeated`). | Callers guess which bit-writing API to use; `fill_bits` duplicates edge-masking math already handled by `BitCursor`. |
| **D3** | **ULEB128 & zigzag varint decoding** | **3 independent implementations**: `thrift/varint.rs` (`read_varint<T>` + `zigzag_decode`), `encoding/rle.rs` (`read_rle_varint` + `read_rle_varint_slow`), and `encoding/delta_binary_packed.rs` (`read_uleb128` + `read_zigzag`). | Three separate overflow/truncation implementations of identical LEB128 math. |
| **D4** | **Nullable dense-block staging wrappers** | **5 separate copies** of the same `match row_validity { AllValid \| AllNull \| Mixed(w) => #[inline(never)] decode_dense_blocks::<W>(...) }` pattern across `alp.rs` (`decode_alp_blocks`), `delta_binary_packed.rs` (`decode_delta_blocks`), `convert.rs` (`decode_converted_rows`), `byte_stream_split.rs`, and `rle.rs` (`decode_dense_bit_blocks`). | Boilerplate duplicated in every encoding file; any staging-buffer optimization (e.g., reader-owned scratch instead of 16 KiB stack zeroing) would have to be changed in 5 places. |
| **D5** | **LSB bit-unpacking dispatch & padded tails** (`src/primitives/bitpack.rs`, 363 prod lines) | **3 parallel families** (`unpack_groups_u8`/`u32`/`u64` + `unpack_group_padded_u8`/`u32`/`u64`) with duplicated match tables and identical zero-pad copy-to-stack wrappers. | High repetition and maintenance surface when tuning or adding SIMD unpack paths. |
| **D6** | **Monolithic `src/column/page.rs`** (1,743 prod lines, 0 unit tests) | Mixes 6 responsibilities in one file: chunk-to-page encoding validation, V1/V2 body prep, level classification/decoding/ancestors, `ValuesState` cursor dispatch, `ActivePage` state machine + `OutputFull` rollback, and dictionary page loading. Also passes `ancestors` separately alongside `Target` through `read_pages` / `ActivePage::read` / `ReadyPage::decode_rows`. | Hard to navigate, hard to unit-test sub-components in isolation, and will become unwieldy once Step 4b adds repetition levels and list/map offset reconstruction. |

---

## 2. Target Layered Architecture & Ownership Rules

The root cause of the current leaks is that **Arrow physical-layout materialization** had no dedicated home in Layer 3, so it spilled downward into Layer 2 (`encoding/`) and Layer 1 (`primitives/`).

Giving Arrow layout materialization an explicit home inside **`src/column/layout/`** (Layer 3) cleanly restores a strict, acyclic, mechanically enforceable 4-layer DAG where **Layers 0–2 have zero knowledge of Arrow**.

### 2.1 Target Layer Map

```text
Layer 0 — Vocabulary, Bounds & Public Errors (zero upward deps)
  src/types.rs          Parquet spec enums & bitmasks
  src/limits.rs         Caller-configured Limits
  src/errors.rs         100% public error types (re-exporting ThriftError)

Layer 1 — Format-Agnostic Primitives & Wire Protocols (imports: Layer 1 internal only; thrift -> primitives::varint)
  src/primitives/
    varint.rs           [NEW] Single canonical ULEB128 (u32/u64) + zigzag (i32/i64)
    bitmap.rs           Bits, BitsMut, BitMaskSlice, ONE BitCursor engine, bytes_ge_mask_{64,tail}, count_ones_bits
    bitpack.rs          Deduplicated LSB bit-unpacking (u8 / u32 / u64)
    spread.rs           Pure dense-to-sparse scatter/deposit (SPREAD_PACKED, spread_*, for_each_set_run)
    bytes.rs            copy_bytes_slack, copy_prefix_within, bounded_u32
  src/thrift/           Compact-protocol reader (delegates varint math to primitives::varint)

Layer 2 — Pure Parquet Format Mechanics (imports: Layers 0–1 ONLY; ZERO Arrow, ZERO simdutf8, ZERO cross-sibling leaks)
  src/page/             Thrift PageHeader wire decoder, header bounds, CRC-32, Codecs, raw V1/V2 section splitting (PageError only)
  src/encoding/         Pure wire-format decoders over &[u8] -> dense Parquet-native values/runs ONLY
    mod.rs              Thin module exports + tiny wire-level helpers (ValueWidth, ByteArrayTruncated)
    rle/                [CONSOLIDATED] Single HybridCore<V> + thin BitRleDecoder / ByteRleDecoder / IntRleDecoder + cold BitPackedMsb
    plain.rs            Pure PLAIN fixed/bits/byte-array slice reading & skipping ONLY
    byte_stream_split.rs Pure dense de-interleaving (SplitDecoder / decode_byte_stream_split)
    delta_binary_packed.rs Pure DeltaDecoder ONLY
    delta_length_byte_array.rs Pure DeltaLengthByteArrayDecoder ONLY (dense lengths + byte slices)
    delta_byte_array/   Pure DeltaByteArrayDecoder ONLY (prefix/suffix reconstruction; NO decimal conversion, NO Arrow offsets)
    alp.rs              Pure AlpDecoder ONLY
    (convert.rs REMOVED from Layer 2 -> moved to Layer 3 column/layout/convert.rs)
    (dictionary.rs REMOVED from Layer 2 -> Arrow DictionaryBuffer moved to Layer 3 column/layout/dictionary.rs)

Layer 3 — Public Sans-I/O Subsystems (imports: Layers 0–2; metadata/ never imports page/encoding/column/primitives)
  src/metadata/         Sans-I/O file opening, footer/schema/chunk-fact extraction (already clean)
  src/column/           Public column reader + Arrow physical-layout assembly
    mod.rs              Public re-exports
    chunk.rs            Chunk descriptor (Parquet Physical/Logical -> Arrow ValuesLayout + Conversion)
    options.rs          ReadOptions
    output.rs           ChunkBytes, AncestorValidity, ColumnOutput, Progress, Stopped
    reader.rs           ColumnReader (page loop, scratch/codecs reuse, chunk bounds)
    errors.rs           [NEW] Internal column decode errors (DecodeError, DecimalByteArrayError)
    layout/             [NEW] Arrow physical-layout materialization (ALL Arrow knowledge lives HERE)
      mod.rs            Target (including ancestors), Step, RowValidity, ValuesDecode, CodesDecode, StoredForm, ValueForm
      blocks.rs         Single canonical nullable dense-block driver (decode_nullable_fixed_blocks, decode_nullable_bit_blocks)
      byte_array.rs     Arrow 32-bit offsets (ByteArrayOutput, spread_offsets_in_place, fill_offsets) + simdutf8 validation
      convert.rs        INT96 -> Arrow Timestamp(Nanosecond), BE Decimal -> Arrow Decimal128/256
      dictionary.rs     Arrow-ready DictionaryBuffer, short-string slots, fixed/byte-array gather, narrow codes
    levels.rs           [NEW] PageLevels, level classification, flat & multi-bit def-level -> Arrow leaf + ancestor bitmaps (BitCursor)
    page/               [SPLIT from 1,743-line column/page.rs]
      mod.rs            Decode, ReadyPage, ActivePage (<= 184 B), DictionaryState, load_dictionary_page, OutputFull rollback
      header.rs         ChunkShape, PageEncoding, PageFormat, ParsedHeader, parse_page_header, validate_header_sizes, check_values_size
      prepare.rs        StoredBody, PendingPage, PrepareContext, classify_levels (CRC + decompress + V1/V2 framing via crate::page)
      values/           ValuesState + the one per-step match; a cursor per encoding (plain, split, delta, alp, rle_boolean)
                        wiring Layer 2 decoders to column/layout/
```

### 2.2 Explicit Import & Dependency Matrix (Mechanically Enforced in `xtask`)

Every non-test section of `src/**/*.rs` will be checked against this exact matrix by `cargo xtask check`:

| Module | Allowed `crate::` Imports | Explicitly Forbidden |
|---|---|---|
| `src/types.rs`, `src/limits.rs` | *(none)* | Everything |
| `src/errors.rs` | `types`, `thrift::{ThriftError, VarintTarget}` | `primitives`, `page`, `encoding`, `metadata`, `column` |
| `src/primitives/*` | `super::*` / `crate::primitives::*` only | `types`, `limits`, `errors`, `thrift`, `page`, `encoding`, `metadata`, `column`, `simdutf8` |
| `src/thrift/*` | `primitives::varint` (and `thrift::*`) | `types`, `limits`, `errors`, `page`, `encoding`, `metadata`, `column` |
| `src/page/*` | `types`, `limits`, `errors::PageError`/`PageStructure`, `thrift` | `primitives`, `encoding`, `metadata`, `column`, internal decode errors |
| `src/encoding/*` | `types`, `errors::{RleError, DeltaError, DeltaByteArrayError, AlpError}`, `primitives` | `page`, `metadata`, `column`, `thrift`, `simdutf8`, `errors::{ReadError, PageError, ChunkError}` |
| `src/metadata/*` | `types`, `limits`, `errors`, `thrift` | `primitives`, `page`, `encoding`, `column` |
| `src/column/*` | `types`, `limits`, `errors`, `primitives`, `page`, `encoding`, `metadata` (public API only) | `thrift` (must go through `page/` or `metadata/`) |

**Additional intra-module rules in `src/encoding/`:**
- Encodings must not form lateral tangles; only spec-level compositions are permitted:
  - `delta_length_byte_array` -> `delta_binary_packed` (per Parquet spec, lengths are `DELTA_BINARY_PACKED`)
  - `delta_byte_array` -> `delta_binary_packed` (per Parquet spec, prefix/suffix lengths are `DELTA_BINARY_PACKED`)
  - `encoding::rle` is self-contained (depends only on `primitives` and `errors::RleError`)
  - `encoding::plain`, `encoding::alp`, and `encoding::byte_stream_split` are completely independent leaf decoders (zero imports of sibling encodings).

---

## 3. Single Canonical Path Consolidations (Detailed Designs)

### 3.1 `primitives/varint.rs` — One ULEB128 + ZigZag Primitive
- **Problem:** Three hand-rolled LEB128 decoders (`thrift/varint.rs`, `encoding/rle.rs`, `encoding/delta_binary_packed.rs`) and two zigzag decoders.
- **Canonical design:**
  - `pub(crate) enum VarintError { UnexpectedEof, Overflow }`
  - `pub(crate) fn read_uleb128_u32(input: &[u8], pos: usize) -> Result<(u32, usize), VarintError>` (inline 1- and 2-byte fast path + `#[cold] #[inline(never)]` slow path — preserving the exact RLE hot-path optimization).
  - `pub(crate) fn read_uleb128_u64(input: &[u8], pos: usize) -> Result<(u64, usize), VarintError>` (inline 1-byte fast path + loop up to 10 bytes).
  - `pub(crate) const fn zigzag_decode_i32(v: u32) -> i32` and `pub(crate) const fn zigzag_decode_i64(v: u64) -> i64`.
- **Callers:**
  - `thrift/varint.rs`: calls `primitives::varint`, maps `VarintError` -> `ThriftError` (preserving exact `offset` and `VarintTarget` diagnostics).
  - `encoding/rle`: calls `read_uleb128_u32`, maps `VarintError` -> `RleError`.
  - `encoding/delta_binary_packed`: calls `read_uleb128_u64` + `zigzag_decode_i64`, maps `VarintError` -> `DeltaError`.

### 3.2 `primitives/bitmap.rs` & `primitives/spread.rs` — One `BitCursor` Engine, Pure Naming
- **Unify bit writing onto `BitCursor`:**
  - `BitCursor` is already borrow-free and supports `push_bits`, `push_word`, `push_repeated`, `flush`, `push_all_ones`, and `push_all_zeros`.
  - **Delete `BitWriter<'a>`** (a thin `{ dst: &'a mut [u8], cursor: BitCursor }` wrapper only used in `rle.rs`, `copy_bits`, and `write_word_bits`).
  - **Reimplement `fill_bits`, `copy_bits`, and `write_word_bits`** directly via `BitCursor` (with `BitCursor::push_repeated` keeping the bulk `slice::fill` fast path for whole-byte runs so performance is identical or faster).
- **Remove Parquet/Arrow concepts from Layer 1:**
  - Rename `ValidityWindow<'a>` -> `BitMaskSlice<'a>` (fields: `bytes: &'a [u8]`, `bit_offset: usize`, `ones_count: u32`).
  - Rename `levels_ge_mask_64` / `levels_ge_mask_tail` -> `bytes_ge_mask_64` / `bytes_ge_mask_tail` (pure SWAR byte-threshold comparison).
  - Rename `for_each_valid_run` -> `for_each_set_run`.
  - **Move `decode_dense_blocks` and `decode_dense_bit_blocks` out of `primitives/spread.rs`** into `column/layout/blocks.rs` (Layer 3), keeping `primitives/spread.rs` strictly pure scatter/deposit kernels (`SPREAD_PACKED`, `spread_values`, `spread_mapped`, `spread_values_width`, `spread_values_width_in_place`, `spread_bits`).

### 3.3 `primitives/bitpack.rs` — Deduplicated LSB Bit-Unpacking
- **Problem:** `unpack_groups_u8`/`u32`/`u64` and `unpack_group_padded_u8`/`u32`/`u64` duplicate the same group-loop skeleton, match dispatch, and stack-padded tail helper three times.
- **Canonical design:**
  - Keep the generated/unrolled per-width kernels (critical for SIMD auto-vectorization), but factor the common padded-tail wrapper (`copy_padded_group<const MAX_BYTES: usize>(src, bit_width)`) and group-loop scaffolding into a single macro or generic helper over `u8`/`u32`/`u64`.

### 3.4 `encoding/rle/` — One Canonical RLE/Bit-Packed Hybrid Core (Zero Arrow Awareness)
- **Problem:** `src/encoding/rle.rs` is 2,696 lines (1,632 prod) with 3 parallel hybrid decoders (`BitRleDecoder`, `LevelRleDecoder`, `RleDecoder`), 2 parallel run-header parsers (`read_run_header_byte`, `read_run_header`), and Arrow `BitWriter` + `PageLevels` baked directly into `LevelRleDecoder::walk_runs`.
- **Canonical design (`src/encoding/rle/`):**
  1. **`core.rs` — Single wire-format state machine (`HybridCore<V>`):**
     - **One `read_run_header`** using `primitives::varint::read_uleb128_u32` (specialized on `V: RleWord`: for `V = u8`, reads 1 repeated byte; for `V = u32`, reads `bit_width.div_ceil(8)` LE bytes — identical generated assembly to `read_run_header_byte` with zero duplicated zero-header/overflow logic).
     - **One compact run-state struct `HybridCore<V>`:**
       - `pos: u32`, `run_left: u32`, `run_value: V`, `bit_offset: u8`, `bit_width: u8`, `kind: CoreRunKind` (`Empty | Repeated | BitPacked`).
       - **Size budget:** For `V = u8`, `HybridCore<u8>` is **12 bytes** (matching today's `BitRleDecoder` and `LevelRleDecoder` — guaranteeing `PageLevels == 16 B` and `ActivePage <= 184 B`). For `V = u32`, `HybridCore<u32>` is **16 bytes**.
     - **One canonical `next_run` / `skip_values` / `advance_bit_packed`** logic handling fastparquet zero-header EOF convention, checked span arithmetic, and bit-packed partial-group cursor tracking (`bit_offset` in `0..8`).
  2. **`bit.rs` — `BitRleDecoder` (1-bit thin front-end over `HybridCore<u8>`):**
     - Pure 1-bit stream decoder for both flat definition levels and `RLE` `BOOLEAN` values.
     - Exposes `decode_bits(&mut self, input: &[u8], dst: &mut BitCursor, dst_bytes: &mut [u8], count: u32) -> Result<u32, RleError>` (returns popcount of `1`s) and `skip(&mut self, input: &[u8], count: u32) -> Result<u32, RleError>` (returns count of `1`s skipped).
     - **Zero** `RleBooleanCursor`, **zero** `RowValidity`/`Target`/`Step`, **zero** `decode_dense_bit_blocks` (those move to `column/page/values.rs` using `column/layout/blocks.rs`).
  3. **`byte.rs` — `ByteRleDecoder` (`2..=8`-bit thin front-end over `HybridCore<u8>`):**
     - Exposes a **pure** run-walking primitive:
       ```rust
       pub(crate) enum ByteRun<'a> {
           Repeated { value: u8, count: u32 },
           /// Pure 2-bit bit-planes for 1..=64 symbols:
           /// `lo_bits` = bit 0 of each symbol, `hi_bits` = bit 1 of each symbol.
           BitPlanes2 { lo_bits: u64, hi_bits: u64, count: u32 },
           /// Unpacked symbol slice (`1..=64` bytes).
           Symbols(&'a [u8]),
       }
       ```
     - `walk_runs(&mut self, input: &[u8], count: u32, emit: impl FnMut(ByteRun<'_>)) -> Result<(), RleError>`
     - Removes `BitWriter`, `max_def`, `leaf_ones`, `PageLevels`, and `BitPackedMsb` from Layer 2.
     - Because `emit` is a generic `impl FnMut`, LLVM inlines the Arrow leaf + ancestor `BitCursor` writes from `column/levels.rs` directly into `walk_runs`, producing identical machine code to today's fused loop while keeping `encoding/rle` 100% Arrow-free.
     - **Bonus for Step 4b:** Repetition levels (`max_rep >= 1`) reuse the exact same `BitRleDecoder` / `ByteRleDecoder::walk_runs` with zero new RLE code.
  4. **`int.rs` — `IntRleDecoder` (`0..=32`-bit thin front-end over `HybridCore<u32>`):**
     - Used for dictionary indices (`RLE_DICTIONARY` / `PLAIN_DICTIONARY`), including the 1-byte `bit_width` prefix helper.
     - Holds `core: HybridCore<u32>` + partial-group `[u32; 8]` tail buffer (~48 B), exposes `next_chunk` (`RleChunk::Repeated` | `RleChunk::Values`) and `skip`.
  5. **`bit_packed_msb.rs` — Deprecated V1 `BIT_PACKED` (~50 lines):**
     - Self-contained cold decoder for legacy MSB-first V1 `BIT_PACKED` levels, emitting `ByteRun::Symbols` to the same `column/levels.rs` consumer.

### 3.5 Separating Pure Parquet Encodings (Layer 2) from Arrow Step Adapters (Layer 3)

Every encoding in `src/encoding/` becomes a **pure dense Parquet decoder** with a uniform, minimal contract:

| Layer 2 Decoder (`src/encoding/`) | Pure Input & Output (Zero Arrow) | Moved to Layer 3 (`src/column/`) |
|---|---|---|
| `rle::{BitRleDecoder, ByteRleDecoder, IntRleDecoder, BitPackedMsb}` | `&[u8]` -> raw bits / `ByteRun` / `RleChunk` | `PageLevels` -> `column/levels.rs`; `RleBooleanCursor` -> `column/page/values.rs` |
| `plain` | `&[u8]` -> fixed/bit ranges, `next_plain_value`, `skip_plain_byte_arrays`, `decode_plain_bits` | `ByteArrayOutput`, `spread_offsets_in_place`, `fill_offsets`, `validate_utf8_byte_arrays` -> `column/layout/byte_array.rs`; `decode_plain_step` -> `column/page/values.rs` |
| `byte_stream_split` | `SplitDecoder` (tracks dense `value_index`/`total_values`), `decode_byte_stream_split::<W>`, `decode_byte_stream_split_width` | `SplitValues`, `SplitCursor::decode_step`, nullable spreading & decimal conversion -> `column/page/values.rs` + `column/layout/{blocks,convert}.rs` |
| `delta_binary_packed` | `DeltaDecoder::new`, `decode(&mut [u8])`, `skip(u32)`, `value_count`, `size_read`, `check_values_read` | `DeltaCursor`, `check_delta_header_value_count`, `decode_delta_blocks` -> `column/page/values.rs` + `column/layout/blocks.rs` |
| `delta_length_byte_array` | `DeltaLengthByteArrayDecoder`: emits dense lengths (`next_lengths_block`) and raw payload slices (or drives a generic `DenseByteSink` trait / callback) | `DeltaLengthCursor`, `DeltaLengthValues`, Arrow offset writing (`ByteArrayOutput`), decimal conversion -> `column/page/values.rs` + `column/layout/{byte_array,convert}.rs` |
| `delta_byte_array/` | `DeltaByteArrayDecoder`: reconstructs dense prefix+suffix values into caller fixed slices or a generic dense byte sink | `DeltaByteArrayValues`, `DeltaByteArrayState` step adapter, `decimal.rs`, Arrow `ByteArrayOutput` -> `column/page/values.rs` + `column/layout/{byte_array,convert}.rs` |
| `alp` | `AlpDecoder::new`, `decode(&mut [u8])`, `skip(u32)`, `value_count`, `size_read`, `check_values_read` | `AlpCursor`, `decode_alp_blocks` -> `column/page/values.rs` + `column/layout/blocks.rs` |
| `dictionary` | *(Removed from Layer 2; 1-byte `bit_width` prefix + `IntRleDecoder` live in `encoding::rle`)* | `DictionaryBuffer`, short-string slot table, Arrow `gather_*`, `spread_codes`, `decode_dictionary_step` -> `column/layout/dictionary.rs` |
| `convert.rs` | *(Removed from Layer 2)* | Moved intact to `src/column/layout/convert.rs` |

> **Zero-overhead seam for `delta_length_byte_array` and `delta_byte_array`:**
> Rather than allocating an intermediate `Vec` or losing `OutputFull` partial-step behavior, Layer 2 exposes a zero-cost dense sink or block cursor:
> - `DeltaLengthByteArrayDecoder` holds the `DeltaDecoder` (for lengths) + payload offset; its block cursor lets Layer 3 (`column/layout/byte_array.rs`) copy straight into Arrow's `values` + `offsets` buffer with `OutputFull` checking, **or** feed directly into `column/layout/convert.rs` for `DecimalFromByteArray`, without Layer 2 ever knowing what an Arrow offset or a `Decimal128` is.
> - `DeltaByteArrayDecoder` (fixed-width & variable-width) reconstructs dense values into either a fixed-width `&mut [u8]` slice or a generic `ByteArraySink` (implemented by Arrow `ByteArrayOutput` in Layer 3 and by decimal conversion in Layer 3), keeping `copy_bytes_slack` / `copy_prefix_within` hot loops completely monomorphized and allocation-free.

### 3.6 `column/layout/blocks.rs` — One Canonical Nullable Dense-Block Driver
- Consolidates all 5 scattered copies (`decode_alp_blocks`, `decode_delta_blocks`, `decode_converted_rows`, `byte_stream_split` nullable path, `rle` bit nullable path) into two `#[inline(never)]` canonical functions in `src/column/layout/blocks.rs`:
  - `decode_nullable_fixed_blocks<const W: usize, E>(row_validity: RowValidity<'_>, dst: &mut [u8], decode_dense: impl FnMut(&mut [u8]) -> Result<(), E>) -> Result<(), E>`
  - `decode_nullable_bit_blocks<E>(row_validity: RowValidity<'_>, dst: BitsMut<'_>, row_count: usize, decode_dense: impl FnMut(BitsMut<'_>, u32) -> Result<(), E>) -> Result<(), E>`
- Handles `AllValid` (direct decode into `dst`), `AllNull` (no-op / zero bits), and `Mixed(window)` (16 KiB / 256 B stack block + `primitives::spread_values` / `spread_bits`) in **one single place**.
- Keeping `#[inline(never)]` preserves stack-frame isolation so `ActivePage::read` never pays for a 16 KiB stack frame on non-nullable or PLAIN paths.

### 3.7 `column/page/` & `column/levels.rs` — Breaking Up the 1,743-Line God File
- Split `src/column/page.rs` (1,743 prod lines, 0 unit tests) into 5 cohesive, unit-testable modules:
  1. `src/column/levels.rs` (~300 lines): `PageLevels` (still `== 16` B), `LevelsEncoding`, `classify_levels`, `decode_levels`, `decode_multi_levels`, `apply_level_run_to_ancestors`, `skip_levels`. Uses Layer 2 `BitRleDecoder` / `ByteRleDecoder` / `BitPackedMsb` + Layer 1 `BitCursor` / `bytes_ge_mask_64`.
  2. `src/column/page/header.rs` (~300 lines): `ChunkShape`, `PageEncoding`, `PageFormat`, `ParsedHeader`, `parse_page_header`, `validate_header_sizes`, `check_values_size`.
  3. `src/column/page/prepare.rs` (~250 lines): `StoredBody`, `PendingPage`, `PrepareContext`, CRC verification, decompression, V1/V2 section framing via `crate::page::*`.
  4. `src/column/page/values.rs` (~450 lines): `ValuesState`, `ValuesBuffers`, `begin`, `decode_step`, `skip`, `check_page_end` — thin dispatch wiring Layer 2 pure decoders to `column/layout/*`.
  5. `src/column/page/mod.rs` (~300 lines): `ReadyPage`, `ActivePage` (preserving `<= 184` B compile-time assertion), `DictionaryState`, `load_dictionary_page`, `OutputFull` rollback.
- **Clean up `Target<'a, 'b>`:** Fold `ancestors: &'a mut [AncestorValidity<'b>]` directly into `Target` so `read_pages` / `ActivePage::read` / `ReadyPage::decode_rows` pass one cohesive per-step output bundle instead of threading `ancestors` alongside `target`.

### 3.8 `errors.rs` & `page/body.rs` Cleanup
- Fix `src/page/body.rs`: `frame_v1_nullable_body` and `frame_v1_bit_packed_body` return a `PageError` (never `DecodeError::LevelsInvalid`), completely severing `page/`'s import of internal decode errors. Stop mutating `PageLayout::values_start` for encoding-specific sub-headers (keep `PageLayout` strictly as raw `(levels, values)` slices and let `column/page/values/` slice off the 1-byte dictionary `bit_width` or 4-byte RLE boolean length prefix).
- Keep all public error enums in `src/errors.rs` (preserving the public API and `Send + Sync` checks in `src/lib.rs`).
- Move internal-only plumbing errors (`DecodeError`, `DecimalByteArrayError`) to `src/column/errors.rs` and `ByteArrayTruncated` to `src/encoding/mod.rs`, leaving `src/errors.rs` 100% public Layer 0 error types.

---

## 4. Finalized Design Decisions

1. **`DictionaryBuffer` lives in Layer 3 (`src/column/layout/dictionary.rs`):** Because `DictionaryBuffer` stores already-converted Arrow values (`INT96 -> ns`, `Decimal128/256`, Arrow-ready short-string slots) and gathers directly into Arrow `ByteArrayOutput` and `CodeWidth` buffers, it belongs in `column/layout/dictionary.rs`. Only the 1-byte `bit_width` prefix parser and `IntRleDecoder` stay in Layer 2 `encoding::rle`.
2. **Internal errors leave `src/errors.rs`:** `DecodeError` and `DecimalByteArrayError` move to `src/column/errors.rs`; `ByteArrayTruncated` moves to `src/encoding/mod.rs`. `src/errors.rs` contains strictly public Layer 0 error types, and `src/page/body.rs` returns `PageError` only.

---

## 5. Performance, Size & Safety Guardrails

Every phase in this refactoring is strictly **behavior-preserving** and gated by automated checks:

| Invariant / Gate | Verification Command | Requirement |
|---|---|---|
| Correctness, lints, docs, layer boundaries | `cargo xtask check` | 100% pass (all 487+ tests, clippy, rustdoc, new `layers` check) |
| Zero `unsafe` in `primitives/`, `encoding/`, `column/` | `#![deny(unsafe_code)]` | Preserved on every touched/created module |
| Struct size budgets | Compile-time `const` asserts in `column/page/` & `column/levels.rs` | `size_of::<ActivePage>() <= 184`, `size_of::<PageLevels>() == 16` |
| Steady-state zero allocations | Existing unit + integration tests | Zero new per-page or per-step heap allocations |
| Throughput & codegen parity | `cargo xtask snapshot pre-refactor` before Phase 1; `cargo xtask bench --against pre-refactor` after Phases 1, 2, 3, and 4 | **No regression > 2%** on any column benchmark (especially `int32_nullable_*`, `struct_*`, `dict_*`, `alp_*`, `delta_*`, `string_*`, `bool_rle_*`) |
| Fuzzing & `internals` feature | `cargo check --all-targets --features internals` + short fuzz smoke on `column_read_arrow_diff` & `page_header_arrow_diff` after Phase 5 | Zero regressions; `benches/` and `fuzz/` unaffected |

---

## 6. Step-by-Step Execution Roadmap

Each phase is self-contained, reviewable, leaves the repo compiling and green under `cargo xtask check`, and can be committed independently.

### Phase 0: Mechanical Layer Enforcement & Benchmark Baseline ✅
**Goal:** Lock in our benchmark baseline and add automated layer-boundary enforcement to `xtask` before moving a single line of `src/`.
1. Capture baseline performance snapshot: `cargo xtask snapshot pre-refactor` (taken at `41296b2`).
2. Add the `layers` step (`xtask/src/layers.rs`) to `cargo xtask check`, in both full and `--fast` runs:
   - Scans non-test production code in every `src/**/*.rs` file for paths anchored at `crate::`, `super::`, or `self::` (use trees expanded, comments, literals, `pub(...)`, and `#[cfg(test)]` items dropped), resolving each to the module file it lands in, plus gated external crates (`simdutf8`, allowed only in Layer 3).
   - Enforces the Layer 0–3 DAG matrix from Section 2.2 (`RULES`; each `encoding/` child is its own unit, so sibling imports fail unless the matrix allows them), with an explicit, phase-grouped `KNOWN_VIOLATIONS` allowlist of exact `file: target` leaks. A new leak fails the check, and so does an allowlist entry whose leak is gone, so the list can only shrink, reaching **empty** by Phase 5.
   - Resolving `super::` paths found sibling edges the audit in Section 1 missed; they are allowlisted under Phase 3 (see Phase 3, step 2).
3. **Gate:** `cargo xtask check` passes.

### Phase 1: Layer 1 (`primitives/` & `thrift/`) Cleanup & Single Canonical Primitives ✅
**Goal:** Eliminate duplicated varint & bit-writing code, deduplicate `bitpack.rs`, and scrub Parquet/Arrow terminology out of `primitives/`.
1. Add `src/primitives/varint.rs` (canonical `read_uleb128_u32`, `read_uleb128_u64`, `zigzag_decode_i32`, `zigzag_decode_i64`).
2. Rewire `src/thrift/varint.rs`, `src/encoding/rle.rs`, and `src/encoding/delta_binary_packed.rs` to use `primitives::varint` (deleting the 3 duplicate ULEB128/zigzag implementations).
3. Unify `src/primitives/bitmap.rs` onto `BitCursor`:
   - Remove `BitWriter<'a>`.
   - Reimplement `fill_bits`, `copy_bits`, and `write_word_bits` via `BitCursor` (preserving bulk byte-fill fast path).
   - Rename `ValidityWindow` -> `BitMaskSlice`, `levels_ge_mask_{64,tail}` -> `bytes_ge_mask_{64,tail}`.
4. Deduplicate `src/primitives/bitpack.rs` (`unpack_groups_{u8,u32,u64}` & `unpack_group_padded_{u8,u32,u64}` shared scaffolding/tail helper).
5. Rename `for_each_valid_run` -> `for_each_set_run` in `src/primitives/spread.rs` (deferring moving `decode_dense_*_blocks` to Phase 3 so Phase 1 stays tightly scoped to Layer 1).
6. Tighten `xtask` layer rules for `primitives/` and `thrift/`.
7. **Gate:** `cargo xtask check` + `cargo xtask bench --against pre-refactor` (verify thrift + column benchmarks have 0% regression).

**As built:**
- Step 1: one generic `read_uleb128::<T: Uleb128>` (`u16`/`u32`/`u64`; inline 1- and 2-byte paths, a cold general path) with `Uleb128::zigzag_decode`, rather than four named functions. Each caller maps `VarintError` to its own error (`ThriftError`, `RleError`, `DeltaError`). The three old decoders accepted exactly the same bytes (a `u32`'s 5th byte `< 0x10`, a `u64`'s 10th byte `<= 1`), so no input changes behaviour. Test encoders live in `primitives::varint::test_support`.
- Step 3: `copy_bits`, `write_word_bits`, `fill_bits` (now `bit_count: u32`, its whole words still a `memset` via `BitCursor::push_repeated`), and the streaming `push_bits` path all run on `BitCursor`. **Deviation:** `BitWriter` stays as a logic-free borrow bundle that forwards to the cursor, because Phase 2 rewrites the RLE walkers that thread it and deletes it then; removing it now would rewrite those hot walkers twice.
- Step 4: one `unpack_groups_with` group loop under the `_w8`/`_w`/`_widened`/`_w64` kernels and one generic `unpack_group_padded::<T: PackedLane>`; the width-dispatch tables are unchanged.
- Step 6: nothing to tighten; `RULES` already allows `thrift` only `primitives::varint::**` and `primitives` nothing.
- Gate (paired, 6 rounds each): thrift 14 faster, 33 unchanged, `thrift_very_wide/skip` +0.5%; column skips 17–21% faster. The first run showed `bool_rle_runs/read` +17.6%: with `fill_bits` as a second caller, LLVM stopped inlining `BitCursor::push_repeated` into `BitRleDecoder::decode_bits`. `#[inline(always)]` restored it (−0.3%); `int32_nullable_dense/read` +1.5% and `int32_nullable_sparse/read` +2.5% (not significant) remain, with the same out-of-line calls as before the refactor.

### Phase 2: Consolidate `src/encoding/rle/` & Remove Arrow `BitWriter` / `PageLevels` From RLE ✅
**Goal:** Collapse the 3 RLE decoders and 2 run-header parsers into one canonical `HybridCore<V>` and move `PageLevels` out of Layer 2 into `src/column/levels.rs`.
1. Convert `src/encoding/rle.rs` into `src/encoding/rle/{mod.rs, core.rs, bit.rs, byte.rs, int.rs, bit_packed_msb.rs}`:
   - `core.rs`: single `HybridCore<V>` state machine + single `read_run_header` (using `primitives::varint`).
   - `bit.rs`: `BitRleDecoder` over `HybridCore<u8>` (12 B).
   - `byte.rs`: `ByteRleDecoder` over `HybridCore<u8>` (12 B) yielding pure `ByteRun::{Repeated, BitPlanes2, Symbols}` — **zero `BitWriter`, zero `max_def`, zero `PageLevels`**.
   - `int.rs`: `IntRleDecoder` over `HybridCore<u32>` + `[u32; 8]` partial-group buffer + dictionary `bit_width` header helper.
   - `bit_packed_msb.rs`: cold V1 `BIT_PACKED` decoder yielding `ByteRun::Symbols`.
2. Create `src/column/levels.rs` and move `PageLevels`, `LevelsEncoding`, `classify_levels`, `decode_levels`, `decode_multi_levels`, `apply_level_run_to_ancestors`, and `skip_levels` there (consuming `BitRleDecoder` / `ByteRleDecoder` / `BitPackedMsb` and streaming into leaf + ancestor `BitCursor`s).
3. Assert `size_of::<PageLevels>() == 16` in `src/column/levels.rs` and `size_of::<ActivePage>() <= 184`.
4. Migrate RLE unit tests cleanly into `src/encoding/rle/` (testing pure RLE wire decoding) and level-to-validity tests into `src/column/levels.rs`.
5. **Gate:** `cargo xtask check` + `cargo xtask bench --against pre-refactor` (specifically inspect `struct_*`, `int32_nullable_*`, `dict_*`, `bool_rle_*`).

**As built:**
- Step 1: `rle/{mod, core, bit, byte, int, bit_packed_msb, boolean, tests}.rs`. `core.rs` holds the one `read_run_header` and `HybridCore<V>` (12 B for `u8`, 16 B for `u32`), used by `ByteRleDecoder` and `IntRleDecoder` (still 48 B: the core's `offset` counts its buffered values, which sit in the high lanes of the group buffer). **Deviations:** `BitRleDecoder` reads headers through `read_run_header` but keeps its own 12-byte run state with the bit folded into the run kind: the shared state cost 6–13% on reads of many short runs (`bool_rle_runs`, `int32_nullable_dense`). `ByteRun::BitPlanes2` carries its planes spread over even bits (`[u64; 2]` each) with `compact_plane`, so the consumer compacts only the mask it needs (one for the leaf, one per ancestor). Runs go to an `#[inline(always)]` `ByteRunSink` rather than a closure: called from 5 places in the walk, a closure stayed out of line (+17% on `struct_*` reads). `RleBooleanCursor` waits in `rle/boolean.rs` for Phase 3.
- Step 2: `column/levels.rs` owns `PageLevels` (`AllValid`, `AllNull`, `Flat`, `Nested`, `NestedMsb`; still 16 B), `LevelsEncoding`, `PageLevels::{classify, values, decode, skip}`, and every check of a level against its maximum. **Addition:** encodings take a `PageValues` summary (`All`, `None`, `Some`, `SomeOrNone`) from `encoding/mod.rs` instead of `PageLevels`, which removed the five `encoding → rle::PageLevels` violations. `BitWriter` is deleted.
- Step 4: wire tests in `rle/tests.rs`; classification, validity, and ancestor proptests (up to 10 ancestors, past the 8 inline cursors) in `column/levels.rs`.
- Also fixed: Phase 1 made the `DELTA_BINARY_PACKED` header reader inline the varint decoder, which pushed `next_miniblock` out of the value loop (+4% on `int32_delta/read`); the header reader is out of line again.
- Gate (paired vs `pre-refactor-apache`: `pre-refactor` plus the relicense's `Cargo.toml` license fields, which the harness compares), the 9 entries whose code changed, `read`/`skip`/`read_1anc`: 7 faster (`int32_struct_d3_mostly_valid/read` −7.3%, `int32_nullable_half/skip` −17.3%), 4 unchanged, `int32_nullable_dense/read` +3.1% (+1.5% of it from Phase 1; the flat decoder's run loop is the old one again). The sweep over every entry runs once at the end of the cleanup rather than per phase.

### Phase 3: Extract Arrow Physical-Layout Layer (`src/column/layout/`) Out of `src/encoding/` ✅
**Goal:** Achieve **zero Arrow knowledge in `src/encoding/`** and **one canonical nullable dense-block driver**.
1. Create `src/column/layout/`:
   - `mod.rs`: move `CodeWidth`, `StoredForm`, `DecimalWidth`, `Conversion`, `ValueForm`, `ValuesDecode`, `CodesDecode`, `Target` (now including `ancestors`), `Step`, `DenseByteArrays`, `RowValidity`, `PageRows`, `check_values_read`, `values_size_error`, `check_header_value_count` out of `src/encoding/mod.rs`.
   - `blocks.rs`: move `decode_dense_blocks` and `decode_dense_bit_blocks` out of `src/primitives/spread.rs` and unify them into the single canonical `decode_nullable_fixed_blocks` and `decode_nullable_bit_blocks` (deleting `decode_alp_blocks`, `decode_delta_blocks`, `decode_converted_rows` wrappers).
   - `convert.rs`: move `src/encoding/convert.rs` here verbatim (plus decimal byte-array adapter from `delta_byte_array/decimal.rs`).
   - `byte_array.rs`: move `ByteArrayOutput`, `ByteArrayDecoded`, `spread_offsets_in_place`, `fill_offsets`, `validate_utf8_byte_arrays` (`simdutf8`), and `decode_byte_array_rows` out of `src/encoding/plain.rs` and `src/encoding/mod.rs`.
   - `dictionary.rs`: move `DictionaryBuffer`, short-string slot cache, `DictionaryValues`, `DictionaryOutput`, `gather_*`, `spread_gather_*`, `write_codes`, `spread_codes`, `fill_codes`, and `decode_dictionary_step` out of `src/encoding/dictionary.rs`.
2. Strip every `*Cursor::decode_step` / `Target` / `Step` / `RowValidity` / `PageLevels` / `DecimalWidth` / `ByteArrayOutput` adapter out of Layer 2:
   - `encoding/alp.rs` -> pure `AlpDecoder` only.
   - `encoding/delta_binary_packed.rs` -> pure `DeltaDecoder` only.
   - `encoding/byte_stream_split.rs` -> pure `SplitDecoder` + `decode_byte_stream_split*` only.
   - `encoding/plain.rs` -> pure PLAIN slice/bit/byte-array primitives only.
   - `encoding/delta_length_byte_array.rs` -> pure `DeltaLengthByteArrayDecoder` emitting dense slices / driving a generic dense byte sink.
   - `encoding/delta_byte_array/` -> pure `DeltaByteArrayDecoder` (delete `decimal.rs` from Layer 2; drive generic dense byte sink / fixed-width slice).
   - `encoding/rle/` -> move `RleBooleanCursor` out to Layer 3.
   - `encoding/dictionary.rs` -> removed (index decoding uses `encoding::rle::IntRleDecoder` directly).
   - `encoding/mod.rs` -> shrinks from 509 lines to ~60 lines (pure module exports + `ValueWidth` + `ByteArrayTruncated`).
   - Sibling edges the `layers` check found beyond Section 1's audit must also go: `byte_stream_split` -> `convert`/`plain::advance_plain_fixed_values`, `convert` -> `plain::{advance_plain_fixed_values, next_plain_value}`, `plain` -> `convert::decode_plain_converted_rows`, `delta_length_byte_array` -> `convert`/`plain`, `dictionary` -> `rle::{RleChunk, RleDecoder}` (resolved by moving `dictionary` to Layer 3), and `delta_byte_array` -> `delta_length_byte_array::{first_negative_length, sum_lengths}` (these length helpers need a home that both may use, such as `delta_binary_packed` or `encoding/mod.rs`).
3. Shrink `KNOWN_VIOLATIONS` in `xtask/src/layers.rs`: `src/encoding/` now has **zero** allowlisted violations — forbidden from importing `simdutf8`, `page`, `metadata`, `column`, `thrift`, or internal column decode errors.
4. **Gate:** `cargo xtask check` + `cargo xtask bench --against pre-refactor` (verify every encoding benchmark stays within ±2%).

**As built:**
- Step 1: created `src/column/layout/{mod, blocks, byte_array, convert, cursors, dictionary}.rs`. `blocks.rs` replaces `primitives::spread::decode_dense_{blocks,bit_blocks}` with `decode_nullable_fixed_blocks` and `decode_nullable_bit_blocks`; `byte_array.rs` owns `ByteArrayOutput`, offset spreading/prefix-sums, UTF-8 validation (`simdutf8`), and the shared `decode_byte_array_rows` step driver; `convert.rs` owns INT96 and decimal conversions across PLAIN, split, delta-length, and delta-byte-array; `dictionary.rs` owns `DictionaryBuffer` and index-to-Arrow gather/code paths. **Deviations:** `Target` still leaves `ancestors` separate until Phase 4 splits `src/column/page.rs`; per-encoding page-step cursors (`SplitCursor`, `DeltaCursor`, `DeltaLengthCursor`, `DeltaByteArrayCursor`, `AlpCursor`, `RleBooleanCursor`, plus `decode_plain_step`) live in `src/column/layout/cursors.rs` until Phase 4 moves step dispatch into `src/column/page/values.rs`.
- Step 2: every decoder in `src/encoding/` is now a pure Parquet wire decoder with zero Arrow, `simdutf8`, `DecodeError`, `PageValues`, or cross-sibling leaks (`encoding/convert.rs`, `encoding/dictionary.rs`, `encoding/rle/boolean.rs`, and `encoding/delta_byte_array/{decimal,variable}.rs` deleted). `src/encoding/mod.rs` shrunk from 509 to 121 lines holding `ValueWidth`, `ByteArrayTruncated`, `DeltaValuesError`, and the shared length helpers (`sum_lengths`, `first_negative_length`) used by `delta_length_byte_array` and `delta_byte_array`.
- Step 3: cleared all 42 Phase 3 entries from `KNOWN_VIOLATIONS` in `xtask/src/layers.rs` (43 → 1 remaining: `src/page/body.rs: errors::DecodeError`, scheduled for Phase 5).
- Codegen fixes that held the 2% gate:
  1. `IntRleDecoder::unpack_tail_group` (`src/encoding/rle/int.rs`) tightened partial-group unpacking for dictionary indices.
  2. `src/column/layout/convert.rs`: `#[inline(never)]` on `decode_converted_rows` and `convert_byte_array_decimals_to_{128,256}` plus branchless two-64-bit-half `decimal128_from_word` with `std::hint::select_unpredictable` (fixed `+2.9%` on `decimal_byte_array/read` to `+0.9% ~`, and sped up `decimal16_nullable_half/read` by `−6.6%`).
  3. `src/column/layout/byte_array.rs`: `#[inline(never)]` on `decode_delta_length_byte_arrays` — inlining it into `decode_byte_array_rows` let LLVM reassociate the 8-lane tree prefix sum into a serial 8-add chain (`+5.3%` nullable / `+14.1%` short); `#[inline(never)]` restored the exact baseline tree and flipped both faster (`−2.0%` nullable, `−1.1%` short).
- Gate (paired vs `pre-refactor-apache`, 6 rounds each, 9 batches / 29 column workloads covering plain, dictionary, byte-stream-split, delta, ALP, RLE bool, byte-array, decimal/INT96, delta-length, and delta-prefix): **11 faster, 0 slower, 18 unchanged (`~`), max positive delta +1.4% (`float_alp/read`, `~`)**. Notable improvements: `bool_rle/read` −6.7%, `decimal16_nullable_half/read` −6.6%, `int64_delta_nullable_half/read` −4.3%, `byte_array_delta_length_nullable_half/read` −2.0%, `bool_rle_nullable_half/read` −1.8%, `double_alp_nullable_half/read` −1.6%, `byte_array_delta_prefix_short/read` −1.3%, `byte_array_delta_length_short/read` −1.1%, `int96_nullable_half/read` −1.1%, `byte_array_nullable_half/read` −0.8%.

### Phase 4: Split `src/column/page.rs` Into Focused, Unit-Testable Modules ✅
**Goal:** Replace the 1,743-line monolithic `src/column/page.rs` with 4 small, cohesive modules and cleanly wire `column/layout/` + `column/levels.rs`.
1. Split `src/column/page.rs` into `src/column/page/`:
   - `header.rs`: `ChunkShape`, `PageEncoding`, `PageFormat`, `ParsedHeader`, `parse_page_header`, `validate_header_sizes`, `check_values_size`.
   - `prepare.rs`: `StoredBody`, `PendingPage`, `PrepareContext`, CRC + decompression + V1/V2 body framing.
   - `values.rs`: `ValuesState`, `ValuesBuffers`, thin step dispatch binding Layer 2 decoders to `column/layout/*`.
   - `mod.rs`: `ReadyPage`, `ActivePage` (`<= 184` B), `DictionaryState`, `load_dictionary_page`, `OutputFull` rollback.
2. Thread `ancestors` inside `Target<'a, 'b>` cleanly through `column/reader.rs` -> `ActivePage::read` -> `ReadyPage::decode_rows`.
3. Add targeted unit tests directly alongside `page/header.rs`, `page/prepare.rs`, `levels.rs`, and `layout/*`.
4. **Gate:** `cargo xtask check` + `cargo xtask bench --against pre-refactor`.

**As built:**
- Step 1: `src/column/page/{mod, header, prepare}.rs` (523, 469, and 345 production lines) and `src/column/page/values/`. `mod.rs` also holds `Decode` (what a read writes), which the reader, the page, and the values step share; `prepare.rs` holds `Prepared` and `classify_levels`, its one caller. `ValuesState` gained `skip` (the per-encoding half of `ReadyPage::skip_rows`) and `decode_step` (the old free `decode_step_values`). **Deviation:** `values/` is a directory, not one `values.rs`: Phase 3 parked the per-encoding cursors in `column/layout/cursors.rs` (1,058 lines), and moving them into one file with the dispatch would have recreated a 1,300-line file. `values/mod.rs` has `ValuesState` and the one per-step `match`, and each encoding's cursor has its own file: `plain.rs` (`PlainCursor`, new, replacing a bare `u32` and the `decode_plain_step`/`check_plain_page_end`/PLAIN-skip free functions), `split.rs`, `delta.rs` (`DeltaCursor`, `DeltaLengthCursor`, `DeltaByteArrayState`), `alp.rs`, and `rle_boolean.rs`. `column/layout/cursors.rs` is deleted. What stayed in `layout/` is what is Arrow-layout and encoding-agnostic: `advance_plain_fixed_values`/`advance_plain_bits` moved to `layout/mod.rs` beside `check_values_read`, since `layout/convert.rs` uses the first; dictionary step dispatch stays in `layout/dictionary.rs` (Section 4, decision 1).
- Step 2: `Target<'a, 'b>` carries `ancestors: &'a mut [AncestorValidity<'b>]`; `batch_target` returns one `Target`, `read_pages` reborrows `ancestors` into each step's target, and `ReadyPage::decode_rows` takes them out (`mem::take`) for the levels and the `OutputFull` rollback before handing the values step the rest. `ActivePage::read` lost its `ancestors` parameter. Measured alone (paired, unfolded vs folded): 0.9% on `bool/read`, the entry with the least work per step.
- Step 3: 30 new unit tests: `page/header.rs` 11 (header kinds, required/V1/V2 formats, sizes-differ, the full encoding-by-values table, `check_values_size`), `page/prepare.rs` 6 (fetch and CRC, required/compressed/direct-decompress, V2 and V1 framing, flat-reversed and nested MSB `BIT_PACKED` levels, encoding prefixes), `page/mod.rs` 1 (`OutputFull` rollback of levels and ancestor null counts, then a skip's catch-up and the page-end check), `layout/mod.rs` 5, `layout/blocks.rs` 4 (staging across 16 KiB and 256 B block boundaries, every block kind, error propagation), `levels.rs` 3 (whole-page fills by ancestor threshold, flat levels copied to every ancestor). `RleBooleanCursor`'s test moved with it. Two of them pin a contract no doc stated: a bitmap fill or spread may write the rest of its last row's byte (rows are appended in order, so nothing is there yet).
- Codegen: with 16 codegen units and thin LTO (the `bench` profile), the split moved functions across units, so three hints restore what one module did: `#[inline]` on `ValuesState::decode_step` (out of line it cost a call per step and pulled `decode_plain_bit_rows` and `decode_plain_converted_rows` inline into it) and on `parse_page_header` and `validate_header_sizes` (out of line they cost `bool/read` 11–12%: about 3,400 pages of 2.5 KB each). `ValuesState::{begin, skip, check_page_end}` stay out of line (per page, and cold), which shrank `ActivePage::read` from 4,104 to 3,064 bytes. Phase 3's `#[inline(never)]` boundaries are unchanged. An `#[inline]` on `ActivePage::read` itself measured 1% and was not kept.
- Gate (paired vs `pre-refactor-apache`, 6 rounds, 22 entries / 33 cases: flat, nullable, nested `read_1anc`/`read_2anc`, dictionary and `read_codes`, byte arrays, delta, ALP, split, decimal, `INT96`, booleans, compressed, and skips): **22 faster, 6 unchanged, 5 slower, every one within 2% but `int32_nullable_dense/read` +3.5%**, which is +0.4% (`~`) against Phase 3 (`p3-head`) and the +3.1% Phase 2 recorded. The others: `byte_array_dict_short/read_codes` +1.9% (+0.1% `~` vs Phase 3), `int32_dict_pow2/read` +1.2%, `float_alp/read` +0.8%, `float_split_nullable_half/read` +0.3%. Faster: `int32_small_pages/skip` −25.4%, `int32_nullable_half/skip` −17.5%, `byte_array_dict_short/skip` −16.8%, `int32/skip` −14.5%, `int32_small_pages/read` −10.0%, `int32_struct_d3_mostly_valid/read` −7.8%, `decimal16_nullable_half/read` −5.2%, `bool_rle/read` −4.6%, `bool/read` −0.7%. Against Phase 3, `bool/read` is +5.6%: it gives back the −5.6% Phase 3 found on it, 0.9% of it the fold and the rest the per-step and per-page calls across the new modules (and `BitCursor::push_bits_streaming`, unchanged, now starts 24 bytes past a 64-byte boundary).

### Phase 5: `page/body.rs` & `errors.rs` Hygiene, Full Enforcement, Docs & Fuzz Verification ✅
**Goal:** Eliminate the final remaining allowlist entries in `xtask`, clean up error boundaries, and update architecture docs.
1. Fix `src/page/body.rs` to return a `PageError` (never `DecodeError::LevelsInvalid`), and stop mutating `PageLayout::values_start` for encoding-specific headers (keep `PageLayout` strictly as raw `(levels, values)` slices and let `column/page/values/` slice off the 1-byte dictionary `bit_width` or 4-byte RLE boolean length prefix).
2. Move internal-only `DecodeError` and `DecimalByteArrayError` out of public `src/errors.rs` into `src/column/errors.rs`, keeping `src/errors.rs` 100% public Layer 0 error types.
3. Empty the `KNOWN_VIOLATIONS` allowlist in `xtask/src/layers.rs` so the strict layer DAG is enforced unconditionally on every `cargo xtask check`.
4. Update `ARCHITECTURE.md` and `docs/subsystems/columns.md` to reflect the new module structure and mechanical enforcement.
5. **Final verification gate:**
   - `cargo xtask check`
   - `cargo check --all-targets --features internals`
   - `cargo xtask bench --against pre-refactor` (full comparison table)
   - Smoke fuzz run on `column_read_arrow_diff` and `page_header_arrow_diff`

**As built:**
- Step 1: `frame_v1_nullable_body` and `frame_v1_bit_packed_body` in `src/page/body.rs` now return `PageError::LevelsTruncated { needed: u64, found: u32 }` (or `PageError::PageTooLarge` if `body.len() > u32::MAX`) instead of `DecodeError::LevelsInvalid`. `PageLayout` stays strictly raw `(levels, values)` slices and is never mutated for encoding sub-headers: `src/column/page/values/mod.rs` (`dictionary_indices`) slices off the 1-byte dictionary `bit_width` prefix and `src/column/page/values/rle_boolean.rs` (`RleBooleanCursor::begin`) slices off the 4-byte `RLE` `BOOLEAN` length prefix. **User-visible error change:** truncated V1 definition-levels bodies (missing 4-byte length prefix, length prefix exceeding body, or truncated V1 `BIT_PACKED` levels) now surface as `ReadError::Page { offset, source: PageError::LevelsTruncated { needed, found } }` instead of `ReadError::LevelsInvalid { offset }` (`size_of::<PageError>() == 16 <= 24`, `size_of::<DecodeError>() <= 24`). Added unit tests in `src/page/body.rs` and updated `src/column/page/prepare.rs`, `src/column/page/values/rle_boolean.rs`, and `tests/integration/raw_pages/bit_packed_levels.rs`.
- Step 2: Created `src/column/errors.rs` and moved internal-only `DecodeError` and `DecimalByteArrayError` out of `src/errors.rs`, leaving `src/errors.rs` 100% public Layer 0 types (`Send + Sync` checks preserved in `src/lib.rs`). Verified `ByteArrayTruncated` had already been moved to `src/encoding/mod.rs` in Phase 3 (absent from `src/errors.rs`).
- Step 3: Emptied `KNOWN_VIOLATIONS` in `xtask/src/layers.rs` (`1 → 0`); `cargo xtask check` now enforces the 4-layer DAG unconditionally (`ok layers (0 known violations left)`).
- Step 4: Updated `ARCHITECTURE.md`, `docs/subsystems/columns.md`, and this plan.
- Codegen & **deviation** (Apple M3 Max 16 KiB stack-page cliff): Pre-bench `nm` diff against `p4-head` confirmed all Phase 3 `#[inline(never)]` boundaries and all three Phase 4 `#[inline]` hints (`ValuesState::decode_step`, `parse_page_header`, `validate_header_sizes`) stayed intact (`ReadyPage::new` inlined into `PendingPage::prepare`). Initial `p5-vs-p4-2` measured `+36.1%` / `+18.3%` on `byte_array_dict_short/read_codes` and `int32_dict_pow2/read_codes` with identical hot-loop instructions; sweeping stack padding proved the 2,048 B stack buffer `[u32; INDEX_BLOCK_LEN]` in `src/column/layout/dictionary.rs` (`decode_dict_emit`, `decode_dict_byte_arrays`) incurs a +300–450 µs penalty whenever Criterion's `alloca` places it across a 16 KiB OS page boundary (12.5% of stack alignments; `pre-refactor-apache` also hit it in `p5-gate-2r.a`). Wrapping the buffer in `#[repr(align(2048))] struct IndexBuf([u32; INDEX_BLOCK_LEN])` (safe Rust, zero allocations, zero extra symbol diffs) guarantees it never crosses a 16 KiB boundary and flipped both `read_codes` workloads faster.
- Gate vs `p4-head` (paired, 6 rounds each, 3 batches / 10 workloads isolating Phase 5's own cost): `bool/read` +0.7% (`~`), `bool_rle/read` −1.3% (faster), `int32_small_pages/read` +3.6% (slower — CGU/layout shift of `decode_plain_fixed_rows` from `mod64=8` to `52`; still −6.9% faster vs `pre-refactor-apache`), `byte_array_dict_short/read` +0.3% (`~`), `byte_array_dict_short/read_codes` −10.3% (faster), `int32_dict_pow2/read` −4.5% (faster), `int32_dict_pow2/read_codes` −22.2% (faster), `bool_rle_nullable_half/read` −0.3% (`~`), `int32_dict_nullable_half/read` −0.9% (faster), `int32_nullable_dense/read` −1.0% (`~`).
- Final gate vs `pre-refactor-apache` (paired, 6 rounds each, 9 batches / 24 entries / 35 workloads — all 22 `p4-final` entries / 33 workloads plus `bool_rle_nullable_half` and `int32_dict_nullable_half`): **21 faster, 13 unchanged (`~`), 1 slower (`int32_nullable_dense/read` +1.7%, improved from +3.5% in Phase 4); zero regressions > 2% across all 35 workloads.**
  - Small/many pages & dictionary highlights: `bool/read` +0.3% (`~`), `bool_rle/read` −6.0%, `int32_small_pages/read` −6.9%, `int32_small_pages/skip` −25.0%, `byte_array_dict_short/read` −0.2% (`~`), `byte_array_dict_short/read_codes` −37.1% (−7.1% vs `p4-final.a` without the 16 KiB cliff), `byte_array_dict_short/skip` −17.5%, `int32_dict_pow2/read` −3.6%, `int32_dict_pow2/read_codes` −35.0% (−22.4% vs `p4-final.a`), `bool_rle_nullable_half/read` −1.0% (`~`), `int32_dict_nullable_half/read` −1.4%.
  - Other notable wins: `int32_nullable_half/skip` −16.9%, `int32_lz4_raw/skip` −14.7%, `int32/skip` −14.4%, `byte_array_short/skip` −13.2%, `int32_struct_d3_mostly_valid/read` −8.3% (`read_1anc` −3.5%, `read_2anc` −2.4% `~`), `decimal16_nullable_half/read` −5.1%, `int32_nullable_half/read` −3.8%, `flba16_delta_prefix_nullable_half/read` −2.5%, `int32_delta/read` −2.4%, `byte_array_delta_length_short/read` −2.1%, `byte_array_delta_prefix_short/read` −1.2%, `double_alp_nullable_half/read` −0.6%.
- Final checks & fuzz: `cargo fmt --all`, full `cargo xtask check` (all 10 steps green, `layers (0 known violations left)`), `cargo check --all-targets --features internals`, and `cargo xtask fuzz --all` (60 s across all 7 targets: `column_read_arrow_diff` 693,835 runs + auto-cmin `6653 -> 6392`, `page_header_arrow_diff` 2,142,878, `metadata_open` 761,857, `metadata_structured` 344,176, `thrift_consistency` 6,169,751, `thrift_marking` 689,081, `thrift_structured` 2,853,888; 0 failures).

---

## 7. How This Cleanly Unlocks Step 4b (Repeated Data: Lists & Maps)

Once Phases 0–5 land, implementing Step 4b (repetition levels + list/map offset reconstruction + cross-page record boundaries) requires **zero changes to Layers 0, 1, or 2**:
- **Layer 2 `page/body.rs`** already splits raw V2 `(rep_levels, def_levels, values)` and will simply add the V1 4-byte rep-levels prefix splitter cleanly inside `page/body.rs`.
- **Layer 2 `encoding/rle/`** already decodes any `1..=8`-bit RLE stream via `BitRleDecoder` / `ByteRleDecoder::walk_runs` — repetition levels reuse the **exact same single canonical RLE core** with zero new decoder code.
- **Layer 3 `column/levels.rs`** is now an isolated module dedicated to level interpretation, so adding repetition-level decoding and list/map offset emission alongside `PageLevels` and `AncestorValidity` stays cleanly separated from value encodings and page framing.
- **Layer 3 `column/layout/`** cleanly encapsulates Arrow buffer materialization (values, validity, ancestors, and soon list/map 32-bit/64-bit offsets), while every Parquet value encoding remains untouched and unaware of nesting.

**Pre-Step 4b housekeeping (completed 2026-12-04, see [`docs/perf/column-read.md`](perf/column-read.md)):**
- ✅ Refreshed all 87 `arrow-rs` column benchmark entries (`cargo xtask bench --reference --bench column` -> `ref column: 280 current`, zero noisy/stale).
- ✅ Audited all 11 fixed-size stack staging buffers across `src/` for Apple Silicon 16 KiB OS page-boundary cliffs: fixed confirmed +17–21% cliff on `src/encoding/byte_stream_split.rs` (`WordBlock`, `#[repr(align(1024))]`, + `#[inline(never)] fn decode_byte_stream_split_words`, eliminating `flba16_split/read` variance across `PAD`), empirically A/B tested and reverted `DenseBlock` (`#[repr(align(16384))]`) in `column/layout/blocks.rs` (net wash `-1.2%..+1.0%` at ~64 KiB probed frame cost), and verified the remaining audited staging buffers clean.
