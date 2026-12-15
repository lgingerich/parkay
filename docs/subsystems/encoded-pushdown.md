# Encoded pushdown subsystem (`src/encoding/`, `src/column/`, `src/pruning/`)

> **Status: Increments 1–8 complete (`Predicate` string patterns, core two-level state machines + global toggle, and all standard Parquet encodings: `Dictionary`, `RLE_BOOLEAN`, `ALP`, `PLAIN`, `DELTA_BINARY_PACKED`, `BYTE_STREAM_SPLIT`, `DELTA_LENGTH_BYTE_ARRAY`, and `DELTA_BYTE_ARRAY`) (2026-12-15).** Defines the architecture, static capability model, explicit two-level state machines, public API toggle, and deep-first rollout plan for Parkay's encoded pushdown layer.

For repo-wide layer rules and invariants, see [`ARCHITECTURE.md`](../../ARCHITECTURE.md). For column-read framing, levels, and the canonical materialized filter path, see [`columns.md`](columns.md). For metadata/page-index pruning and statistics trust rules, see [`pruning.md`](pruning.md).

---

## 1. Goals & Architectural Invariants

Encoded pushdown evaluates predicates and prunes pages/vectors **directly on encoded data-page bytes** without materializing full columns into staging buffers.

Every design decision enforces four invariants:

1. **Capabilities are static per encoding, resolved once per chunk and once per page.** Each encoding declares an exact `const` `PushdownCapabilities` bitmask (`PageEncoding::pushdown_capabilities`). At chunk start (`ChunkPlan`, `ReadOptions`, `PreparedPredicate`) and once per data page (`parse_page_header` → `PageEncoding`), a single pure state transition resolves the typed action for that page. There is no ad-hoc capability probing or complex fallback branching inside hot loops.
2. **Strict 4-layer DAG preserved.**
   - **Layer 2 (`src/encoding/`):** Owns all wire-format decoding, skipping, and compressed-domain predicate evaluation over Layer 1 `primitives::BitsMut` selection masks (`ScalarCompareOp`, `NumericCompareOp`, `DeltaCompareOp`, `AlpDecoder::eval_f32`/`eval_f64`, `DeltaDecoder::eval`, `eval_byte_stream_split`, `DeltaLengthByteArrayDecoder::eval`, `DeltaByteArrayDecoder::eval`, `BitRleDecoder::eval_bool`, `IntRleDecoder::eval_single_code`/`eval_bitset`, `eval_plain_bits`, `eval_plain_byte_arrays`). Zero imports from `pruning/` or `column/`.
   - **Layer 3 (`src/column/`):** Owns `PreparedPredicate`, `PushdownCapabilities`, `ChunkFilter` → `PageFilterAction` state machines, page-body resolution, definition-level nullness/compaction/scattering (`primitives::compact_bits` / `spread_bits`), and thin per-encoding page cursors (`column/page/values/`).
3. **One canonical materialized fallback and differential oracle.** Any `(encoding, predicate)` combination not covered by an encoding's static capability mask—and every value predicate when encoded pushdown is disabled—routes cleanly to the canonical 256-row `Materialized` path. Every encoded pushdown path is differentially tested against `Materialized`.
4. **Zero steady-state allocations, Tiger Style naming, and `#![deny(unsafe_code)]`.** Reusable scratch (dictionary match bitset, index buffer, `InScratch`, `alp_unsorted_scratch`) lives in `ReaderStorage`.

---

## 2. Public API Toggle

Encoded pushdown is controlled by a single, global boolean toggle (not per-encoding), defaulting to `true` and propagated across all three workspace crates following the pattern of `verify_checksums`:

| Crate | Type | Methods | Default |
|---|---|---|---|
| `parkay` | `ReadOptions` (`src/column/options.rs`) | `with_encoded_pushdown(bool)` / `encoded_pushdown() -> bool` | `true` |
| `parkay-arrow` | `ArrowSchemaOptions` (`src/schema/mod.rs`), propagated into `ParquetFile` (`encoded_pushdown() -> bool`), `ParquetRecordBatchReaderBuilder`, `ParquetRecordBatchStreamBuilder`, `RowGroupFilterMachine`, `RowGroupFilterController` | `with_encoded_pushdown(bool)` / `encoded_pushdown() -> bool` | `true` |
| `parkay-datafusion` | `ParkayOptions` (`src/options.rs`) | `with_encoded_pushdown(bool)` / `encoded_pushdown() -> bool` | `true` |

**Semantics when `encoded_pushdown == false`:**
- `ChunkFilter` for any value predicate resolves directly to `ChunkFilter::Values(ValuesFilter::Materialized)`.
- Value predicates bypass dictionary bitset evaluation, ALP vector pruning/delta comparison, RLE run evaluation, zero-copy PLAIN evaluation, `DELTA_BINARY_PACKED` miniblock evaluation, `BYTE_STREAM_SPLIT` byte-plane evaluation, zero-copy `DELTA_LENGTH_BYTE_ARRAY` slice evaluation, and in-place `DELTA_BYTE_ARRAY` evaluation, routing directly to `PageFilterAction::Materialized`.
- `LevelsOnly` predicates (`AlwaysFalse`, `AlwaysTrue`, `IsNull`, `IsNotNull`) and all-zero incoming selection page skips remain active (they operate on definition levels and selection bitmasks, not value encodings).
- This gives callers a clean escape hatch and provides an exact A/B benchmark and differential-oracle toggle (`encoded_pushdown(true)` vs. `encoded_pushdown(false)` must always produce bit-identical `RowSelection` results and decoded batches).

---

## 3. Predicate Vocabulary *(built — Increment 1)*

`parkay::pruning::Predicate<'a>` (and `parkay_arrow::FilterPredicate` / `ColumnFilter`) supports:
- Comparisons & membership: `Eq`, `NotEq`, `Lt`, `LtEq`, `Gt`, `GtEq`, `Between { low, high }`, `In(&[Value])`
- Nullness: `IsNull`, `IsNotNull`
- String patterns & ASCII case-insensitivity: `StartsWith`, `EndsWith`, `Contains`, `Like` (with `ignore_ascii_case: bool`), `EqIgnoreAsciiCase`, `NotEqIgnoreAsciiCase`, `InIgnoreAsciiCase`

Canonical zero-allocation byte-pattern matchers (`bytes_contains`, `bytes_like_match`) live in `parkay::pruning` and are shared by both `parkay` and `parkay-arrow`. `ColumnPruner` prunes `UnsignedBytes` row groups and pages on case-sensitive `StartsWith` and leading-literal `Like` patterns without per-page allocations. `parkay-datafusion` translates non-negated, case-sensitive SQL `LikeExpr` on `BYTE_ARRAY` columns directly into `FilterPredicate::Like` (leaving Unicode `ILIKE` on `DataFusionBatchPredicate`).

---

## 4. Static Per-Encoding Capabilities (`PushdownCapabilities`)

Every data-page encoding declares its active pushdown capabilities as a `const` bitmask (`PushdownCapabilities(u8)` in `src/column/predicate.rs`, queried via `PageEncoding::pushdown_capabilities(self)` in `src/column/page/header.rs`):

- `NONE` (`0`): routes to `PageFilterAction::Materialized`
- `DIRECT_COMPARE`: `Eq` / `NotEq` / `Lt` / `LtEq` / `Gt` / `GtEq` / `Between`
- `DIRECT_IN`: `In`
- `STRING_PATTERN`: `StartsWith` / `EndsWith` / `Contains` / `Like`
- `IGNORE_ASCII_CASE`: ASCII case-insensitive (`ignore_ascii_case == true`, `EqIgnoreAsciiCase`, `NotEqIgnoreAsciiCase`, `InIgnoreAsciiCase`)

### Implemented Capability Matrix

| `PageEncoding` | Capabilities | Layer 2 Kernel |
|---|---|---|
| `Dictionary(_)` | `DIRECT_COMPARE \| DIRECT_IN \| STRING_PATTERN \| IGNORE_ASCII_CASE` | `IntRleDecoder::eval_single_code` / `eval_bitset` (`src/encoding/rle/int.rs`) |
| `Plain` | `DIRECT_COMPARE \| DIRECT_IN \| STRING_PATTERN \| IGNORE_ASCII_CASE` | `eval_plain_bits` / `eval_plain_byte_arrays` (`src/encoding/plain.rs`) + zero-copy `eval_staged_block` for fixed-width |
| `RleBoolean` | `DIRECT_COMPARE` | `BitRleDecoder::eval_bool` (`src/encoding/rle/bit.rs`) |
| `Alp(Float \| Double)` | `DIRECT_COMPARE` | `AlpDecoder::eval_f32` / `eval_f64` (`src/encoding/alp.rs`) |
| `DeltaBinaryPacked(Int32 \| Int64)` | `DIRECT_COMPARE` | `DeltaDecoder::eval` (`src/encoding/delta_binary_packed.rs`) |
| `ByteStreamSplit(AsStored(4 \| 8))` | `DIRECT_COMPARE` | `eval_byte_stream_split` (`src/encoding/byte_stream_split.rs`) |
| `DeltaLengthByteArray(ByteArray { validate_utf8: false })` | `DIRECT_COMPARE \| DIRECT_IN \| STRING_PATTERN \| IGNORE_ASCII_CASE` | `DeltaLengthByteArrayDecoder::eval` (`src/encoding/delta_length_byte_array.rs`) |
| `DeltaByteArray(ByteArray { validate_utf8: false } \| Fixed(_))` | `DIRECT_COMPARE \| DIRECT_IN \| STRING_PATTERN \| IGNORE_ASCII_CASE` | `DeltaByteArrayDecoder::eval` (`src/encoding/delta_byte_array/mod.rs`) |
| `DeltaBinaryPacked(Int32Narrow(_))`, other `ByteStreamSplit(_)`, other `DeltaLengthByteArray(_)`, other `DeltaByteArray(_)` | `NONE` | Routes to `Materialized` |

Note: Dictionary-encoded converted columns (`INT96`, `Decimal128`/`256`) still use dictionary pushdown because `DictionaryBuffer` stores already-converted dictionary entries. For `PLAIN`, converted columns (`ValuesDecode::Converted(_)`) and UTF-8-validated `BYTE_ARRAY` columns (`validate_utf8: true`) route to `PageFilterAction::Materialized` in `resolve_page_filter_action`.

---

## 5. Explicit Two-Level State Machine

Filtering resolves cleanly at the two natural Parquet format boundaries—**column-chunk start** and **data-page start**—and dispatches directly onto the page's existing `ValuesState` cursor (`src/column/reader/filter.rs` → `src/column/page/filter.rs` → `src/column/page/values/mod.rs`):

### Level 1: `ChunkFilter` (resolved once at `ColumnReader::filter()` start)

```rust
enum ChunkFilter {
    /// Predicate is decided without reading any encoded values.
    LevelsOnly(LevelsFilter),
    /// Predicate requires inspecting column values.
    Values(ValuesFilter),
}

enum LevelsFilter {
    AlwaysFalse,
    AlwaysTrue,
    IsNull,
    IsNotNull,
}

enum ValuesFilter {
    /// Decode 256-row blocks into Arrow layout, then evaluate `PreparedPredicate`.
    /// Chosen when `ReadOptions::encoded_pushdown() == false`.
    Materialized,
    /// Use encoding-native pushdown on any page whose static `PushdownCapabilities`
    /// satisfy `required_capabilities`.
    Pushdown {
        required_capabilities: PushdownCapabilities,
        /// Lazily evaluated once when the first dictionary-encoded page is reached.
        dictionary: Option<DictionaryMatchSummary>,
    },
}
```

### Level 2: `PageFilterAction` (resolved once per data page from `PageEncoding`)

```rust
enum EncodedFilter<'a> {
    DictionarySingleCode { code: u32 },
    DictionaryBitset,
    RleBoolean(bool),
    AlpFloat(ScalarCompareOp<f32>),
    AlpDouble(ScalarCompareOp<f64>),
    PlainFixed(ValueWidth),
    PlainBits(bool),
    Bytes(BytesPredicate<'a>),
    Delta(DeltaCompareOp),
    ByteStreamSplit(NumericCompareOp),
}

enum PageFilterAction<'a> {
    /// Never fetch, checksum, or decompress the page body.
    Skip { clear_selection: bool },
    /// Evaluate definition levels only (uses V2 raw-level fast path when unprepared and consumed whole).
    LevelsOnly { is_null: bool },
    /// Evaluate directly on `ValuesState` via `ActivePage::eval_encoded`.
    EncodedPushdown(EncodedFilter<'a>),
    /// Decode 256-row blocks into Arrow layout, then evaluate `PreparedPredicate`.
    Materialized,
}
```

**Page execution inside `ActivePage::eval_encoded` (`src/column/page/filter.rs`):**
1. Resolve the page body once.
2. Handle `PageLevels` uniformly (zero encoding-specific branches):
   - `PageLevels::AllNull` → `selection.fill(false); self.skip(row_count);`
   - `PageLevels::AllValid` → call `ready.values.eval_predicate(...)` directly over the full selection span.
   - `PageLevels::Flat` / `Nested` / `BitPackedMsb` → 256-row block loop: skip all-zero incoming selection blocks; for `Mixed` blocks compact `block_sel` through `validity_buf` via `primitives::compact_bits` (skipping value evaluation if every selected row is null), evaluate dense values via `ready.values.eval_predicate(...)`, and scatter results back via `primitives::spread_bits`.
3. Validate `ready.values.check_page_end(...)` when `remaining_after == 0`.

---

## 6. First Deep Vertical Slice: `ALP` (`FLOAT`, `DOUBLE`) *(built — Increment 3)*

Implemented directly in `src/encoding/alp.rs` (`AlpDecoder::eval_f32` / `eval_f64`) with a thin 125-line page cursor in `src/column/page/values/alp.rs`:

1. **`O(1)` unselected-vector skipping:** Before loading a vector header, checks `any_bit_set` over the vector's span; all-zero vectors jump straight past via the offset table (`AlpDecoder::skip`).
2. **`O(1)` vector pruning:** For monotonic vectors (`for_signed.checked_add_unsigned(max_delta).is_some()`), binary-searches `0..=max_delta` using ALP's exact two-step IEEE-754 decode formula into a `VectorDeltaRule` (`AllFalse`, `AllTrue`, `InRange`, `OutsideRange`), handling `NaN` targets explicitly. Vectors with `num_exceptions == 0` and `AllFalse`/`AllTrue` resolve in `O(1)` without unpacking any deltas.
3. **Integer-space delta tiles & exception patching:** Non-trivial monotonic spans unpack deltas in 128-element L1 tiles, compare in unsigned integer space into a 32-byte match mask, and patch raw IEEE-754 exceptions in last-write-wins order (preserving exact `NaN` / `-0.0` semantics).
4. **Cold wrapping-FOR fallback:** Rare vectors whose signed FOR addition wraps fall back cleanly to `#[cold] eval_wrapping_for_subblock`.

---

## 7. Phased Rollout Plan

1. **Increment 1 — String-pattern `Predicate` extensions *(done)*:**
   - Added `StartsWith`, `EndsWith`, `Contains`, `Like`, `EqIgnoreAsciiCase`, `NotEqIgnoreAsciiCase`, `InIgnoreAsciiCase` across `parkay`, `parkay-arrow`, and `parkay-datafusion`.
2. **Increment 2 — Core state machines & public toggle *(done)*:**
   - Added `with_encoded_pushdown(bool)` across `parkay`, `parkay-arrow`, and `parkay-datafusion`.
   - Implemented `PushdownCapabilities`, `ChunkFilter`, `PageFilterAction`, `EncodedAction`/`EncodedFilter`, `ActivePage::eval_encoded`, and Layer 2 RLE evaluation kernels (`BitRleDecoder::eval_bool`, `IntRleDecoder::eval_single_code`/`eval_bitset`).
3. **Increment 3 — Deep `ALP` pushdown vertical slice *(done)*:**
   - Implemented `AlpDecoder::eval_f32`/`eval_f64` with `O(1)` unselected-vector skip, `O(1)` vector pruning, vectorized 8-lane integer-space delta comparison, `O(1)` analytic delta inversion, exception patching, wrapping-FOR fallback, and full differential tests (`encoded_pushdown(true)` vs. `false`).
4. **Increment 4 — Zero-copy `PLAIN` vertical slice *(done)*:**
   - Implemented `eval_plain_bits` and `eval_plain_byte_arrays` in Layer 2 (`src/encoding/plain.rs`) plus zero-copy fixed-width `eval_fixed` in `src/column/page/values/plain.rs`, unified `EncodedFilter` + `ValuesPage` + `FilterContext`, and differential tests across `INT32`, `BOOLEAN`, and `BYTE_ARRAY`.
5. **Increment 5 — `DELTA_BINARY_PACKED` vertical slice *(done)*:**
   - Generalized `FloatCompareOp<T>` into `ScalarCompareOp<T>`, added `DeltaCompareOp` and `DeltaDecoder::eval` (`EvalSink` with `O(1)` constant/monotonic-progression pruning, tree-reduced 8-lane prefix sums, and byte-aligned 64-bit match-bit buffering), and differential tests across `INT32`, `UINT_32`, and `INT64`.
6. **Increment 6 — `BYTE_STREAM_SPLIT` vertical slice *(done)*:**
   - Added `NumericCompareOp` and `eval_byte_stream_split` in Layer 2 (`src/encoding/byte_stream_split.rs`) using MSB-first order-preserving byte-plane comparison in 64-value cache-line blocks with `O(1)` unselected-block skip, early-out before lower byte streams, exact IEEE-754 `-0.0`/`+0.0`/`NaN`/`±Inf` handling, and differential tests across `FLOAT`, `DOUBLE`, `INT32`, `UINT_32`, and `INT64`.
7. **Increment 7 — Zero-copy `DELTA_LENGTH_BYTE_ARRAY` vertical slice *(done)*:**
   - Added `DeltaLengthByteArrayDecoder::eval` in Layer 2 (`src/encoding/delta_length_byte_array.rs`) evaluating borrowed value slices directly over 512-length blocks with `O(1)` unselected-block skip, plugged into `BytesPredicate` / `EncodedFilter::Bytes`, with full differential tests.
8. **Increment 8 — In-place `DELTA_BYTE_ARRAY` vertical slice *(done)*:**
   - Added `DeltaByteArrayDecoder::eval` in Layer 2 (`src/encoding/delta_byte_array/mod.rs`) rebuilding prefix-encoded `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY` values in place in the reused `previous` buffer without copying shared prefixes, with `rebuild_last_value` back-to-front skipping on unselected 512-value blocks, wired through `EncodedFilter::Bytes`.
9. **Future encodings:**
   - Custom encodings (e.g., `FRSE`) plug into the same static `PushdownCapabilities` + `ChunkFilter` → `PageFilterAction` → `ValuesState::eval_predicate` seam.
