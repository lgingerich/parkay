# Encoded pushdown subsystem (`src/column/`, `src/pruning/`, `src/encoding/`)

> **Status: Design settled; Increment 1 (string-pattern `Predicate` extensions) done (2026-12-15).** Defines the architecture, static capability model, explicit two-level state machines, public API toggle, and deep-first rollout plan for Parkay's encoded pushdown layer, targeting **`ALP` (`FLOAT`, `DOUBLE`)** as the first full vertical slice.

For repo-wide layer rules and invariants, see [`ARCHITECTURE.md`](../../ARCHITECTURE.md). For column-read framing, levels, and the canonical materialized filter path, see [`columns.md`](columns.md). For metadata/page-index pruning and statistics trust rules, see [`pruning.md`](pruning.md).

---

## 1. Goals & Architectural Invariants

Encoded pushdown evaluates predicates, prunes pages/blocks, and performs selective decoding **directly on encoded data-page bytes** without materializing full columns into staging buffers.

Every design decision below enforces four invariants:

1. **Capabilities are static per encoding, resolved once per chunk and once per page.** Each encoding declares an exact `const` `PushdownCapabilities` bitmask. At chunk start (`ChunkPlan`, `ReadOptions`, `PreparedPredicate`) and once per data page (`parse_page_header` → `PageEncoding`), a single pure state transition selects the exact action for that page. There is no ad-hoc capability probing or complex fallback branching inside hot loops.
2. **Strict 4-layer DAG preserved.** Layer 2 (`src/encoding/`) stays pure Parquet wire decoding with zero imports from `pruning/` or `column/`. Encoded pushdown logic, `PushdownCapabilities`, `PreparedPredicate`, and state machines live in Layer 3 (`src/column/`). Layer 2 exposes only format-native wire primitives (runs, ALP vector headers/skips/exceptions, delta miniblocks, byte-stream lanes).
3. **One canonical materialized fallback and differential oracle.** Any `(encoding, values_decode, predicate)` combination not covered by an encoding's static capability mask—and every value predicate when encoded pushdown is disabled—routes cleanly to the existing canonical 256-row `Materialized` path. Every encoded pushdown path is differentially tested and fuzzed against `Materialized`.
4. **Zero steady-state allocations, Tiger Style naming, and `#![deny(unsafe_code)]`.** Reusable scratch (dictionary match bitset, index buffer, `InScratch`) lives in `ReaderStorage`. No abbreviations in identifiers (`dictionary`, `capabilities`, `selection`, `frame_of_reference`, `bit_width`).

---

## 2. Public API Toggle

Encoded pushdown is controlled by a single, global boolean toggle (not per-encoding), defaulting to `true` and propagated across all three workspace crates following the exact pattern of `verify_checksums`:

| Crate | Type | Methods | Default |
|---|---|---|---|
| `parkay` | `ReadOptions` (`src/column/options.rs`) | `with_encoded_pushdown(bool)` / `encoded_pushdown() -> bool` | `true` |
| `parkay-arrow` | `ArrowSchemaOptions` (`src/schema/mod.rs`), propagated through `ParquetFile`, `ParquetRecordBatchReaderBuilder`, `ParquetRecordBatchStreamBuilder`, `FilterPipeline` | `with_encoded_pushdown(bool)` / `encoded_pushdown() -> bool` | `true` |
| `parkay-datafusion` | `ParkayOptions` (`src/options.rs`) | `with_encoded_pushdown(bool)` / `encoded_pushdown() -> bool` | `true` |

**Semantics when `encoded_pushdown == false`:**
- `ChunkFilter` for any value predicate resolves directly to `ChunkFilter::Values(ValuesFilter::Materialized)`.
- Value predicates bypass dictionary bitset evaluation, page/block compressed pruning, and all encoding-native filter kernels, routing directly to `PageFilterAction::Materialized`.
- `read_selected` bypasses `NativeMaskDecode` and uses standard `SkipRuns` / `DecodeThenCompact`.
- `LevelsOnly` predicates (`AlwaysFalse`, `AlwaysTrue`, `IsNull`, `IsNotNull`) and all-zero incoming selection page skips remain active (they operate on definition levels and selection bitmasks, not value encodings).
- This gives callers a clean escape hatch and provides an exact A/B benchmark and differential-oracle toggle (`encoded_pushdown(true)` vs. `encoded_pushdown(false)` must always produce bit-identical `RowSelection` results and decoded batches).

---

## 3. Predicate Vocabulary *(built — Increment 1)*

`parkay::pruning::Predicate<'a>` (and `parkay_arrow::FilterPredicate` / `ColumnFilter`) supports:
- Comparisons & membership: `Eq`, `NotEq`, `Lt`, `LtEq`, `Gt`, `GtEq`, `Between { low, high }`, `In(&[Value])`
- Nullness: `IsNull`, `IsNotNull`
- String patterns & ASCII case-insensitivity: `StartsWith`, `EndsWith`, `Contains`, `Like` (with `ignore_ascii_case: bool`), `EqIgnoreAsciiCase`, `NotEqIgnoreAsciiCase`, `InIgnoreAsciiCase`

`ColumnPruner` prunes `UnsignedBytes` row groups and pages on case-sensitive `StartsWith` and leading-literal `Like` patterns. `parkay-datafusion` translates non-negated, case-sensitive SQL `LikeExpr` on `BYTE_ARRAY` columns directly into `FilterPredicate::Like` (leaving Unicode `ILIKE` on `DataFusionBatchPredicate`).

---

## 4. Static Per-Encoding Capabilities (`PushdownCapabilities`)

Every data-page encoding declares its exact pushdown capabilities once as a `const` bitmask in Layer 3 (`src/column/page/filter.rs`):

```rust
/// Static pushdown feature set supported by a `(PageEncoding, ValuesDecode)` pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) struct PushdownCapabilities(u16);

impl PushdownCapabilities {
    pub const NONE: Self                  = Self(0);
    /// O(1) / O(log D) whole-page reject before scanning rows (e.g., dictionary summary).
    pub const PAGE_PRUNE: Self            = Self(1 << 0);
    /// O(1) intra-page block/vector pruning from compressed metadata (e.g., ALP vector bounds).
    pub const BLOCK_PRUNE: Self           = Self(1 << 1);
    /// O(1) evaluation of repeated/constant runs (RLE runs, DELTA `bit_width == 0`).
    pub const RUN_EVAL: Self              = Self(1 << 2);
    /// Direct evaluation of `Eq`/`NotEq`/`Lt`/`LtEq`/`Gt`/`GtEq`/`Between` without materializing.
    pub const DIRECT_COMPARE: Self        = Self(1 << 3);
    /// Direct evaluation of `In` without materializing.
    pub const DIRECT_IN: Self             = Self(1 << 4);
    /// Native `StartsWith`/`EndsWith`/`Contains`/`Like` evaluation.
    pub const STRING_PATTERN: Self        = Self(1 << 5);
    /// Native ASCII case-insensitive (`ignore_ascii_case`) evaluation.
    pub const IGNORE_ASCII_CASE: Self     = Self(1 << 6);
    /// Honors incoming `RowSelection` mask during encoded filtering (skips unselected blocks/vectors).
    pub const SELECTION_MASK_FILTER: Self = Self(1 << 7);
    /// Decodes only selected rows directly from compressed bytes (`read_selected`).
    pub const SELECTION_MASK_DECODE: Self = Self(1 << 8);
    /// O(1) random-access seek across unselected blocks/vectors.
    pub const RANDOM_ACCESS_SKIP: Self    = Self(1 << 9);
}
```

### Static Capability Matrix (`const fn pushdown_capabilities(PageEncoding, ValuesDecode)`)

| Encoding (+ `ValuesDecode`) | `PAGE_PRUNE` | `BLOCK_PRUNE` | `RUN_EVAL` | `DIRECT_COMPARE` | `DIRECT_IN` | `STRING_PATTERN` | `IGNORE_ASCII_CASE` | `SELECTION_MASK_FILTER` | `SELECTION_MASK_DECODE` | `RANDOM_ACCESS_SKIP` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`ALP`** (`FLOAT`, `DOUBLE`) *(1st deep target)* | — | Yes | — | Yes | — | — | — | Yes | Yes | Yes |
| **`RLE_DICTIONARY` / `PLAIN_DICTIONARY`** | Yes | — | Yes | Yes | Yes | Yes | Yes | Yes | — | — |
| **`RLE` (`BOOLEAN`)** | — | — | Yes | Yes | — | — | — | Yes | — | — |
| **`PLAIN`** (unconverted `Fixed` / `Bits`) | — | — | — | Yes | Yes | — | — | Yes | Yes | Yes |
| **`PLAIN`** (unconverted `ByteArray`) | — | — | — | Yes | Yes | Yes | Yes | — | — | — |
| **`DELTA_BINARY_PACKED`** (`INT32`, `INT64`) | — | — | Yes | Yes | — | — | — | — | — | — |
| **`BYTE_STREAM_SPLIT`** (unconverted) | — | — | — | Yes | — | — | — | Yes | Yes | Yes |
| **`DELTA_LENGTH_BYTE_ARRAY`** (`ByteArray`) | — | — | — | Yes | Yes | Yes | Yes | Partial | — | — |
| **`DELTA_BYTE_ARRAY`** (`ByteArray`) | — | — | — | Yes | — | Partial | — | — | — | — |
| **Any converted form** (`INT96`, `Decimal128`/`256`) | — | — | — | — | — | — | — | — | — | — |

`PreparedPredicate::required_capabilities()` maps each predicate to the exact capability bits an encoding must advertise:
- `Eq`/`NotEq`/`Lt`/`LtEq`/`Gt`/`GtEq`/`Between` → `DIRECT_COMPARE`
- `In` → `DIRECT_IN`
- `StartsWith`/`EndsWith`/`Contains`/`Like` → `STRING_PATTERN` (plus `IGNORE_ASCII_CASE` if `ignore_ascii_case == true`)
- `EqIgnoreAsciiCase`/`NotEqIgnoreAsciiCase` → `DIRECT_COMPARE | IGNORE_ASCII_CASE`
- `InIgnoreAsciiCase` → `DIRECT_IN | IGNORE_ASCII_CASE`

---

## 5. Explicit Two-Level State Machine

Query engines (such as `parkay-arrow` and `parkay-datafusion`) ask Parkay to perform two jobs per row group:
1. **Filter (`ColumnReader::filter`):** narrow a `RowSelection` bitmask for one column's predicate.
2. **Materialize (`ColumnReader::read_selected`):** decode only surviving `1` rows of each projected column.

Inside `ColumnReader`, filtering resolves cleanly at the two natural Parquet format boundaries—**column-chunk start** and **data-page start**—and dispatches directly onto the page's existing `ValuesState` cursor (no shadow encoding enum).

### Level 1: `ChunkFilter` (resolved once at `ColumnReader::filter()` start)

```rust
/// Chunk-level filter execution plan, resolved once from `(ChunkPlan, ReadOptions, PreparedPredicate)`.
enum ChunkFilter {
    /// Predicate is decided without reading any encoded values.
    LevelsOnly(LevelsFilter),
    /// Predicate requires inspecting column values.
    Values(ValuesFilter),
}

enum LevelsFilter {
    /// Zero rows can match (e.g., `col = NaN`, `IN ()`, `IS NULL` on required column).
    AlwaysFalse,
    /// Every row matches (`IS NOT NULL` on required column); keep selection as-is and skip pages.
    AlwaysTrue,
    /// Match null rows only via definition levels.
    IsNull,
    /// Match non-null rows only via definition levels.
    IsNotNull,
}

enum ValuesFilter {
    /// Decode 256-row blocks into Arrow layout, then evaluate `PreparedPredicate`.
    /// Chosen when `encoded_pushdown == false` or for converted chunks (`INT96` / `Decimal`).
    Materialized,
    /// Use encoding-native pushdown on any page whose static `PushdownCapabilities`
    /// satisfy `required_capabilities`.
    Pushdown {
        required_capabilities: PushdownCapabilities,
        dictionary: DictionaryFilterState,
    },
}

/// Lazy dictionary evaluation state shared across all dictionary pages in one chunk.
enum DictionaryFilterState {
    /// Dictionary has not been loaded/evaluated yet (never loaded if no selected dictionary page is hit).
    Unloaded,
    /// Zero dictionary entries match; skip every dictionary page without reading its body.
    AllFalse,
    /// Every dictionary entry matches; dictionary pages reduce to `LevelsOnly { is_null: false }`.
    AllTrue,
    /// Exactly one dictionary entry matches; compare `code == target_code` without bitset lookup.
    SingleCode { code: u32 },
    /// Multiple dictionary entries match; look up each code in `ReaderStorage::dict_match_bits`.
    Bitset,
}
```

### Level 2: `PageFilterAction` (resolved once per data page from `PageEncoding`)

```rust
/// Per-page filter action, resolved once when a data page begins.
enum PageFilterAction {
    /// Never fetch, checksum, or decompress the page body.
    /// (`clear_selection = true` for `AlwaysFalse` / `DictionaryFilterState::AllFalse`;
    ///  `clear_selection = false` for all-zero incoming selection / `AlwaysTrue`.)
    Skip { clear_selection: bool },
    /// Evaluate definition levels only (uses V2 raw-level fast path when unprepared and consumed whole).
    LevelsOnly { is_null: bool },
    /// Page's static `PushdownCapabilities` satisfy `required_capabilities`:
    /// evaluate directly on `ValuesState` via `ActivePage::filter_encoded`.
    EncodedPushdown,
    /// Decode 256-row blocks into Arrow layout, then evaluate `PreparedPredicate`.
    Materialized,
}
```

**Page execution inside `ActivePage::filter_encoded`:**
1. Resolve the page body once.
2. Handle `PageLevels` uniformly:
   - `PageLevels::AllNull` → `selection.fill(false); self.skip(row_count);`
   - `PageLevels::AllValid` → call `ready.values.filter_dense(...)` (skipping all-zero blocks/vectors in `selection`).
   - `PageLevels::Flat` / `Nested` / `BitPackedMsb` → 256-row block loop: skip all-zero selection blocks (advancing levels and values without filtering); for active blocks decode 256 definition levels into `BlockValidity::{AllNull, AllValid, Mixed { valid_count }}` and call `ready.values.filter_dense` / `filter_mixed`.
3. Validate `ready.values.check_page_end(...)` when `remaining_after == 0`.

**Selected-read integration (`ColumnReader::read_selected` in `src/column/selection.rs`):**
- `select_page_strategy` adds `NativeMaskDecode` alongside `SkipAll`, `ReadAll`, `SkipRuns`, and `DecodeThenCompact`.
- Chosen when `ReadOptions::encoded_pushdown()` is `true` and `page_encoding.pushdown_capabilities(values_decode).contains(SELECTION_MASK_DECODE)` (and selection is neither all-0 nor all-1).
- Dispatches directly onto `ValuesState::decode_selected(...)`.

---

## 6. First Deep Vertical Slice: `ALP` (`FLOAT`, `DOUBLE`)

`ALP` is the first encoding built out to full depth because it exercises almost every pushdown capability at once in one self-contained encoding (`src/encoding/alp.rs` + `src/column/page/values/alp.rs`):

1. **Layer 2 wire primitives (`src/encoding/alp.rs`):**
   - Pure ALP wire helpers with zero predicate knowledge:
     - `peek_vector_header(section) -> Result<AlpVectorHeader, AlpError>` exposing `(exponent, factor, frame_of_reference, bit_width, exception_count, value_count)`
     - `skip_current_vector(section)` (`O(1)` via the `u32` offset table)
     - `decode_vector_deltas_and_exceptions(...)` / exception-only iteration `(position, raw_float)`
2. **`O(1)` vector pruning (`BLOCK_PRUNE`):**
   - Because ALP's two-step scaling `((frame_of_reference + delta) as f64) * POW10[factor] * NEG_POW10[exponent]` is monotonically non-decreasing over `delta in 0..=(1 << bit_width) - 1`, every non-exception value in the vector lies in `[min_float, max_float]`.
   - If the predicate is disjoint from `[min_float, max_float]` (or fully contains it):
     - With `exception_count == 0`: clear or keep the entire vector's selection bits in `O(1)` and advance via `skip_current_vector` without unpacking a single bit.
     - With `exception_count > 0`: fill the vector's selection with the non-exception result, then evaluate only the `exception_count` raw IEEE-754 exception values (preserving exact `NaN` / `-0.0` semantics) and patch their positions.
3. **Compressed-domain integer-space comparison (`DIRECT_COMPARE`):**
   - For mixed vectors, invert the float predicate (`Eq`, `NotEq`, `Lt`, `LtEq`, `Gt`, `GtEq`, `Between`) into exact integer delta bounds `delta_low..=delta_high` for that vector's `(exponent, factor, frame_of_reference, bit_width)`, verified by forward-decoding the boundary deltas `d - 1`, `d`, `d + 1` with ALP's exact two-step formula (falling back to decoded vector comparison if the vector's range overflows or loses precision).
   - Unpack bit-packed deltas in L1 tiles, compare purely in integer space into a `u64` match mask, then patch exception positions.
4. **`O(1)` selection-aware skipping (`SELECTION_MASK_FILTER` & `SELECTION_MASK_DECODE`):**
   - During `filter()`: any whole vector whose incoming `RowSelection` bits are all `0` is skipped in `O(1)` via the offset table.
   - During `read_selected()` (`NativeMaskDecode`): skip unselected vectors in `O(1)` and decode only vectors containing selected rows.

---

## 7. Phased Rollout Plan

1. **Increment 1 — String-pattern `Predicate` extensions *(done)*:**
   - Added `StartsWith`, `EndsWith`, `Contains`, `Like`, `EqIgnoreAsciiCase`, `NotEqIgnoreAsciiCase`, `InIgnoreAsciiCase` across `parkay`, `parkay-arrow`, and `parkay-datafusion`.
2. **Increment 2 — Core state machines & public toggle:**
   - Add `with_encoded_pushdown(bool)` across `parkay`, `parkay-arrow`, and `parkay-datafusion`.
   - Implement `PushdownCapabilities`, `ChunkFilter`, `LevelsFilter`, `ValuesFilter`, `DictionaryFilterState` (including `SingleCode`), `PageFilterAction`, and `ActivePage::filter_encoded`.
   - Migrate existing `RLE_DICTIONARY` and `RLE` (`BOOLEAN`) onto `ValuesState` + `ActivePage::filter_encoded`; add `NativeMaskDecode` hook in `selection.rs`.
3. **Increment 3 — Deep `ALP` pushdown vertical slice:**
   - Layer 2 vector-level wire primitives in `src/encoding/alp.rs`.
   - `O(1)` vector pruning (`AllFalse`/`AllTrue` + exception patching), integer-space delta comparison, `O(1)` selection-aware skipping in `filter()` and `read_selected()`.
   - Differential tests (`encoded_pushdown(true)` vs. `encoded_pushdown(false)`), fuzzing, and paired `cargo xtask bench --against` measurements.
4. **Increment 4+ — Additional encodings (one deep slice at a time, gated on benchmark evidence):**
   - `PLAIN` (`Fixed`, `Boolean`, `ByteArray`), `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BINARY_PACKED`, `BYTE_STREAM_SPLIT`, `DELTA_BYTE_ARRAY`, and future custom encodings (e.g., `FRSE`).
