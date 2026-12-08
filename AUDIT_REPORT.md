# Parkay Codebase Performance & Redundancy Audit

- **Scope:** `src/` (~36.2k LOC across Layers 0–3, read-only audit)
- **Objective:** Structural and multiplicative inefficiencies — redundant passes across layers, dual/divergent implementations, boundary/zeroing overhead, and wasteful data flow.
- **Note on Existing Architecture:** Parkay's strict four-layer acyclic DAG (`ARCHITECTURE.md`) and earlier consolidations (`encoding/rle/core.rs`, `thrift/wire.rs`, `primitives/varint.rs`, `primitives/bytes.rs`, `column/layout/blocks.rs`) are already unusually clean. The findings below represent the genuine remaining structural bottlenecks and cross-layer redundancies verified in code.

---

## 1. Coverage Map

Seven parallel audit tracks (5 vertical end-to-end execution flows + 2 cross-cutting sweeps) covered 100% of `src/`:

| Track | Type | End-to-End Scope & Key Entry Points Traced |
|---|---|---|
| **1. Metadata & Open Flow** | Vertical | `metadata::open`, `Metadata::new`, `Metadata::extract`, `Metadata::column_orders` → `metadata/wire/{file_metadata,schema_element,column_chunk,statistics,key_value}.rs` → `metadata/template/{mod,compare}.rs` → `thrift/{reader,skip,marks,wire,varint,types}.rs` |
| **2. Page Framing & Decompression** | Vertical | `ColumnReader::{read,read_pages,read_repeated_pages,skip,skip_repeated_pages,load_dictionary}` → `column/page/{mod,header,prepare}.rs` → `page/{mod,wire,header,body,codec}.rs` (`Codecs`, Snappy/LZ4/Gzip/Brotli/Zstd) |
| **3. Levels & Repeated Structural Flow** | Vertical | `ColumnReader` → `column/{levels,repeated,batch,output}.rs` (`PageLevels`, `RepetitionLevels`, `walk_levels_with`, `BatchTarget`) → `encoding/rle/{core,bit,byte,int,bit_packed_msb}.rs` → `primitives/{bitmap,bitpack,spread}.rs` |
| **4. Fixed, Boolean, Dict & Conversion Values** | Vertical | `ValuesState::decode_step` → `column/page/values/{plain,rle_boolean,split,delta,alp}.rs` → `column/layout/{mod,blocks,dictionary,convert}.rs` → `encoding/{plain,byte_stream_split,delta_binary_packed,alp,rle/{int,bit}}.rs` |
| **5. Variable-Length / Byte-Array & String Values** | Vertical | `column/page/values/{plain,delta}.rs` → `column/layout/{byte_array,dictionary,blocks,mod}.rs` → `encoding/{plain,delta_length_byte_array,delta_byte_array/{mod,fixed}}.rs` → `primitives/{bytes,spread}.rs` |
| **6. Duplication & Drift Sweep** | Cross-Cutting | Side-by-side comparison across `encoding/rle/`, `encoding/delta_*`, `levels.rs` vs `repeated.rs`, `column/layout/*`, `column/page/*`, `batch.rs`, `metadata/template/` vs `thrift/skip.rs`, `page/body.rs` V1 vs V2, and `primitives/` |
| **7. Boundary & Abstraction Overhead Sweep** | Cross-Cutting | Layer 0–3 boundaries (`types.rs`, `limits.rs`, `errors.rs`, `primitives/`, `thrift/`, `page/` ↔ `column/page/`, `encoding/` ↔ `column/layout/`, `BatchTarget` / `OutputBuffer` / `ValuesBuffers` / `ReaderStorage`) |

**Intentionally Skipped (Out of Scope):** `tests/`, `xtask/`, `bench-support/`, `fuzz/`, and `docs/`. Inline `#[cfg(test)]` modules were inspected only where test abstractions leaked into production code (see Finding #11).

---

## 2. Executive Summary Table

Ranked by **Impact-to-Effort** (highest leverage first):

| # | Status | Scope | Category | Summary | Impact | Effort | Primary Locations |
|---:|:---:|---|---|---|:---:|:---:|---|
| 1 | **Done** | **Flow (Metadata)** | Wasteful Data Flow | Optional `dictionary_page_offset` (field 11) in `LOCATION_FIELDS` defeats early exit on every non-dictionary column chunk, forcing full Thrift skips over `statistics` & `encoding_stats` | **H** | **L** | `src/metadata/wire/column_chunk.rs:11-18, 99-111, 161-163` |
| 2 | **Done** | **Systemic** | Boundary & Zeroing | Unconditional 2–16 KiB stack zero-fills per step in `blocks.rs` & `dictionary.rs`, uncollapsed `SlotValidity::Mixed` steps in `PageLevels::decode`, and redundant single-block `count_ones_bits` | **H** | **L–M** | `src/column/levels.rs:353-387`, `src/column/layout/blocks.rs:54-94`, `src/column/layout/dictionary.rs:554-626` |
| 3 | **Done** | **Flow (Repeated)** | Wasteful Data Flow | Permanent misalignment poisoning in 64-entry repeated level walks (`BitRleDecoder::decode_word` & `ByteRleDecoder::walk_runs`) triggers out-of-line streaming & double group unpacking on ~87.5% of multi-batch reads | **H** | **L–M** | `src/column/repeated.rs:1033-1114`, `src/encoding/rle/bit.rs:207-237`, `src/encoding/rle/byte.rs:278-313` |
| 4 | **Done** | **Systemic** | Redundant Passes / Quadratic | Compounding `O(K²)` rollback & re-decode storms on variable-width `OutputFull`: `DELTA_BYTE_ARRAY::value_size_left` full-page re-decode, single-string `needed` in `decode_dict_byte_arrays`, and unbounded eager level decoding | **H** | **M** | `src/encoding/delta_byte_array/mod.rs:126-149`, `src/column/layout/dictionary.rs:657-667`, `src/column/page/mod.rs:101-135, 186-248` |
| 5 | **Done** | **Systemic** | Boundary & Memory | `DictionaryBuffer` clears & memset-zeroes full buffers per chunk, double-copies short strings through `offsets`, retains dual representations, and loads eagerly before checking page encoding | **H** | **M** | `src/column/layout/dictionary.rs:72-186, 956-999`, `src/column/reader.rs:350-355, 458-463, 634-641` |
| 6 | **Done** | **Systemic** | Boundary & Data Flow | Compressed DataPage V2 copies already-uncompressed levels into `scratch`, and partial `skip` on V2 repeated pages eagerly loads dictionary & decompresses values | **H** | **M** | `src/column/page/prepare.rs:141-177`, `src/column/reader.rs:623-646`, `src/column/page/mod.rs:63-71, 741-793` |
| 7 | **Done** | **Flow (Page/Codec)** | Boundary & Zeroing | `BrotliAllocator::alloc_cell` truncates reused buffers, causing repeated multi-MiB ring-buffer zero-filling whenever page sizes vary | **M–H** | **L** | `src/page/codec.rs:436-464` |
| 8 | **Done** | **Systemic** | Redundant Passes | `validate_utf8_byte_arrays` double-scans non-ASCII buffers from byte 0 and checks every ASCII offset boundary | **M** | **L** | `src/column/layout/byte_array.rs:827-844` |
| 9 | **Done** | **Flow (Values)** | Redundant Passes | `BitRleDecoder::walk_runs` hardcodes `push_bits::<true>`, computing and discarding popcounts on every `RLE` `BOOLEAN` bit-packed word | **M** | **L** | `src/encoding/rle/bit.rs:187, 235`, `src/column/page/values/rle_boolean.rs:111-115` |
| 10 | **Done** | **Systemic** | Dual / Drifted Helpers | Shared primitive & fast-path drift: private SWAR `varint_end` missing in `thrift/skip.rs`; `levels_bounded` missing in `repeated.rs`; bit-by-bit `valid_row_index` + redundant `copy_within` in `byte_array.rs`; missing `AllNull`/`AllValid` fast paths in `spread_bits` / `spread_values_width` | **M** | **L** | `src/thrift/skip.rs:282-302`, `src/column/repeated.rs:308-346`, `src/column/layout/byte_array.rs:670-790`, `src/primitives/spread.rs:337-448` |
| 11 | **Done** | **Systemic** | Dual Implementations | Duplicated orchestration & test-only abstraction leak: `SlotBuffer` vs `AncestorOutput` (with fast-path drift & proptest coverage gap), `ActivePage` prepare preambles (with `unreachable!()`s), and `BatchTarget` slicing | **M** | **M** | `src/column/repeated.rs:647-976`, `src/column/page/mod.rs:585-793`, `src/column/batch.rs:64-268, 420-513` |
| 12 | **Done** | **Flow (Metadata)** | Memory Retention | `Metadata::new` copies and retains dead raw Thrift schema bytes in every file's `Metadata::footer` even when `Schema` is shared across files | **M** | **L–M** | `src/metadata/file.rs:44-58`, `src/metadata/wire/file_metadata.rs:127-151, 208-221` |
| 13 | **Done** | **Flow (Metadata)** | Broken Reuse / Redundant | `Run::pass` never promotes matching `alternate` templates to `primary` (permanent double-compare after an outlier RG), and `stepped_end` ignores `template.variables()` to re-discover known variables from scratch | **M** | **L–M** | `src/metadata/template/mod.rs:542-574`, `src/metadata/template/compare.rs:124-182, 240-250` |
| 14 | **Done** | **Flow (Values)** | Redundant Passes & Staging | `BYTE_STREAM_SPLIT` decimals triple-stage, double-zero (20 KiB), and bypass SIMD const-width split; fixed-width `convert_decimals` has per-value bounds checks & unhoistable `select_unpredictable` | **M** | **M** | `src/column/layout/convert.rs:168-187, 508-530, 572-638` |
| 15 | **Done** | **Flow (Repeated)** | Redundant Passes | Per-64-entry `BitCursor` churn & duplicate `ge_mask`/`slots` computation in `walk_levels_with`, missing bulk-run paths in `walk_levels_with`/`skip_rows`, and per-parent bounds checks in `append_offsets` | **M** | **M** | `src/column/repeated.rs:484-576, 1033-1114`, `src/column/levels.rs:150-183` |
| 16 | **Done** | **Systemic** | ABI & Boundary Overhead | Redundant `ValidityMissing` checks thread 32+ byte `ReadError` & `page_offset: u64` through hot inner decode calls (`#[inline(never)] decode_nested`, `ReadyPage::decode_*`); per-run `assert!`s in dict byte arrays | **M** | **M** | `src/column/levels.rs:327-359, 792-803`, `src/column/page/mod.rs:87-169`, `src/column/layout/dictionary.rs:633-650` |
| 17 | **Done** | **Flow (Values)** | Redundant Work | Repeated runtime integer divisions per RLE run/block in `FixedGatherWidth` + missing `W = 2` specialization; per-vector/block stack re-zeroing in `AlpDecoder::decode_range` & delta decimals | **L–M** | **L** | `src/column/layout/dictionary.rs:271-294, 497-521, 725-731`, `src/encoding/alp.rs:874`, `src/column/layout/convert.rs:226, 319` |
| 18 | **Done** | **Flow (Metadata & Primitives)** | Allocations / Code Size | `Templates` leaves `Marks` at capacity 0 on RG 0; `column_orders` pays `2 × column_count` recursive `skip_struct` calls on `open`; 103 monomorphized `unpack_groups_*` loops in `bitpack.rs` *(A/B bench proved `unpack_groups_widened` must be retained: staging was 17–49% slower)* | **L–M** | **L–M** | `src/metadata/template/mod.rs:182-196`, `src/metadata/wire/file_metadata.rs:190-194`, `src/primitives/bitpack.rs:17-347` |

---

## 3. Detailed Findings

### Part A: Systemic / Cross-Cutting Findings

---

#### [DONE] Finding #2: Unconditional Per-Step Stack Zeroing (2–16 KiB), Uncollapsed `SlotValidity::Mixed` Steps & Redundant `count_ones_bits`
- **Category:** Boundary & Zeroing Overhead / Redundant Passes *(Converged across Tracks 3, 4, 7)*
- **Evidence & Call Chain:**
  - `PageLevels::decode` (`src/column/levels.rs:353-387` for `Flat`; `src/column/levels.rs:792-849` for `decode_nested`) computes the exact `valid_count` for the step, then unconditionally returns `SlotValidity::Mixed(BitMaskSlice { bytes, bit_offset, ones_count })` even when `ones_count == entry_count` or `ones_count == 0` (unlike `repeated_slot_validity` at `src/column/page/mod.rs:364-384`, which collapses both).
  - Downstream on every `SlotValidity::Mixed` step (and every dictionary step):
    - `decode_mixed_fixed_blocks` (`src/column/layout/blocks.rs:54-94`) executes `let mut block = [0_u8; DENSE_BLOCK_SIZE];` (**16 KiB** at line 71) unconditionally—used by `DELTA_BINARY_PACKED`, `DELTA_BYTE_ARRAY` fixed-16, `ALP`, `BYTE_STREAM_SPLIT`, and all `INT96`/Decimal conversions. The code's own comment (`blocks.rs:64-67`) notes this zeroing already measured **8.4%** of `float_split_nullable_half` at 8,192 rows, and is 4× the output size on 1,024-row `i32`/`f32` batches.
    - `decode_dict_emit` (`src/column/layout/dictionary.rs:554-599`) zeroes `IndexBuf([0_u32; 512])` (**2 KiB**, `#[repr(align(2048))]` at line 562) *before* checking `SlotValidity::AllNull` (line 567), and zeroes `dense_scratch` (up to **8 KiB** for `W = 16`, line 572) on every `Mixed` step even when blocks are all-valid, all-null, or repeated runs.
    - `decode_dict_byte_arrays` (`src/column/layout/dictionary.rs:625`) zeroes **2 KiB** `IndexBuf` and `decode_delta_byte_arrays` (`src/column/layout/byte_array.rs:440`) zeroes **4 KiB** `LengthBlocks` even when `value_count == 0` (because `decode_byte_array_slots` at `byte_array.rs:93-116` always invokes `decode_dense`).
    - `decode_mixed_fixed_blocks` (`blocks.rs:79`), `decode_mixed_bit_blocks` (`blocks.rs:141`), and `decode_dict_emit` (`dictionary.rs:576`) re-run `count_ones_bits` on every block even when `row_count <= block_row_count` (single-block steps where `window.ones_count` is already known).
- **Why It Matters:** **Per-step** amplification across every nullable non-PLAIN encoding and every dictionary column, proportionally worst on 1,024–4,096 row batches and sparse/clustered-null pages.
- **Recommended Fix:**
  1. Collapse `valid_count == entry_count => SlotValidity::AllValid` and `valid_count == 0 => SlotValidity::AllNull` in `PageLevels::decode` (`Flat` and `decode_nested`), and short-circuit `value_count == 0` in `decode_byte_array_slots` and `SlotValidity::AllNull` before buffer init in `decode_dict_emit`.
  2. Hold a reusable `dense_staging: Vec<u8>` (16 KiB high-water, allocated once on first nullable mixed use) and lazily allocated `Option<Box<IndexBuf>>` (preserving 2048-byte alignment) on `ReaderStorage` (`src/column/reader.rs:91-100`), lent via `ValuesBuffers` (`src/column/page/values/mod.rs:71-77`) — zero `unsafe`, zero per-step zeroing.
  3. Skip `count_ones_bits` when `block_rows == row_count` (reuse `window.ones_count`).
- **Risks / Behavioral Drift:**
  - **Verified subtlety in `src/column/page/values/plain.rs:224-227`:** `decode_plain_dense_byte_arrays` uses `SlotValidity::AllValid => page.left` to estimate `values_left_min` for `OutputFull::needed`. Collapsing a mixed page's all-valid step to `SlotValidity::AllValid` would make `page.left` include nulls later in the page (which `repeated_slot_validity` already does today). Pass whether the *page* is all-valid (or use `value_count` unless `levels.is_all_valid()`) so the `needed` hint stays exact.
  - For `decode_nullable_bit_blocks`, an all-null step on a mixed page must still write `0` bits via `fill_bits` and clear trailing bits in the last byte (`blocks.rs:151`).
  - Keep `#[inline(never)]` on `decode_mixed_fixed_blocks` and preserve 2048-byte alignment on `IndexBuf` (Apple M3 Max 16 KiB page-straddle invariant at `dictionary.rs:34-38`).

---

#### [DONE] Finding #4: Quadratic `O(K²)` Rollback & Re-Decoding Storms on Variable-Width `OutputFull` Pauses
- **Category:** Redundant Passes & Wasteful Data Flow *(Converged across Tracks 3, 5, 6)*
- **Evidence & Call Chain:**
  Three compounding mechanisms trigger when streaming variable-width data through a fixed-size output buffer that hits `Stopped::OutputFull` `K` times per page:
  1. **`DELTA_BYTE_ARRAY` prefix re-decoding (`O(K × N)`):** `DeltaByteArrayState::decode_step` (`src/column/page/values/delta.rs:302-315`) → `DenseByteArrays::new(..., || Ok(self.decoder.value_size_left(section)?))` → `DeltaByteArrayDecoder::value_size_left` (`src/encoding/delta_byte_array/mod.rs:126-149`). Every `OutputFull` clones `self.prefix_lengths` and decodes + sums **all remaining prefix lengths in the entire page** just to compute the `needed` hint.
  2. **Dictionary byte-array single-string `needed` storm:** `decode_dict_byte_arrays` (`src/column/layout/dictionary.rs:657-667`) bypasses `DenseByteArrays::new` and returns `output_full_needed: gathered.next_value_size` (the length of **one** string). A caller following `src/column/output.rs:488-489` (*"grow the named buffer by at least `needed` bytes and call again"*) hits `OutputFull` on every single string, triggering `*rle = rle_before; rle.skip(...)`, `spread_offsets_in_place`, and `rewalk_repeated_step` per string.
  3. **Unbounded eager level decoding + rollback:** `read_pages` (`src/column/reader.rs:473`) passes `slots_left.min(page.entries_left())` and `BatchTarget::leaf_slot_room` (`src/column/batch.rs:325`) returns `u32::MAX` for `BatchValues::Variable`. `ReadyPage::decode_step` (`src/column/page/mod.rs:101-135`) and `decode_repeated_step` (`page/mod.rs:186-248`) eagerly decode the entire page/batch of levels before writing any values. On `OutputFull`, `PageLevels::rewind_step` (`src/column/levels.rs:419-440`) re-skips levels and `count_ones_bits`-scans all dropped ancestor slots, while `rewalk_repeated_step` (`page/mod.rs:279-308`) restores `AncestorSnapshot` and re-walks both rep and def streams and rewrites all validity & offset buffers from scratch.
- **Why It Matters:** Turns streaming fixed-buffer reads of large `BYTE_ARRAY` pages from `O(N)` into `O(K²)` (levels, offsets, bitmaps, and `DELTA_BYTE_ARRAY` prefix streams).
- **Recommended Fix:**
  1. Cache `value_size_left: Option<u64>` on `DeltaByteArrayState` on the first `OutputFull` of a page and subtract `decoded.dst_written` on subsequent steps/skips (`O(1)` thereafter).
  2. In `decode_dict_byte_arrays`, compute `needed` from the remaining entries in the already-decoded RLE chunk (`len * (count - gathered.count)` for repeated runs; sum of `&index_buf.0[gathered.count..count]` lengths for value runs) and route through `DenseByteArrays::new`.
  3. Cap per-step level decode counts for `ValuesLayout::Variable` when `values` buffer room is small relative to remaining entries (e.g., bounded sub-steps scaled by `values_room` / observed average string length, floored at 256–1024 slots).
- **Risks / Behavioral Drift:**
  - Computing `DeltaByteArrayDecoder::value_size_left` once on first `OutputFull` preserves exact `needed` and negative-length validation errors.
  - Increasing `decode_dict_byte_arrays`'s `needed` from 1 string to the remaining chunk stays within the documented contract (*"always at least enough for the next slot or value"*, `output.rs:493-495`); update the doc comment accordingly.
  - Sub-stepping repeated variable-width reads must preserve `row_state` transitions and `WalkStop` precedence (`RowBudget` vs `LeafSlotsFull` vs `BufferFull`).

---

#### [DONE] Finding #5: `DictionaryBuffer` Per-Chunk Full-Buffer Zeroing, Double-Copy Byte-Array Loading, Dual Retention & Eager Load
- **Category:** Boundary & Memory Overhead / Wasteful Data Flow *(Converged across Tracks 2, 5, 7)*
- **Evidence & Call Chain:**
  - `ColumnReader::load_dictionary` (`src/column/reader.rs:676-698`) → `ActivePage::load_dictionary` (`src/column/page/mod.rs:802-878`) → `DictionaryBuffer::{clear, prepare_fixed, prepare_byte_arrays, finish_byte_arrays, byte_array_entries_build}` (`src/column/layout/dictionary.rs:72-163`):
    1. `prepare_fixed` (`dictionary.rs:88, 95`) and `prepare_byte_arrays` (`dictionary.rs:112-115`) call `self.clear()` (resetting `len = 0`) followed immediately by `resize(..., 0)` — zero-filling the entire fixed-width buffer, the entire `uncompressed_size` byte-array buffer (over-sized by `4 × entry_count` PLAIN length bytes), and `offsets` (`4 × entry_count`) right before `ActivePage::read` overwrites them.
    2. `byte_array_entries_build` (`dictionary.rs:139-140`) truncates `values` and resizes to `bytes_written + DICT_VALUE_PAD` (32 B), which can trigger a **second reallocation** when `4 × entry_count < 32` and destroys the high-water `len`.
    3. For short-string dictionaries (`len_max <= 32 && entry_count <= 65_536`), lines 154–161 zero-fill `short_slots` (up to **2 MiB**) and `short_lens`, then copy every string a **second time** from `values` into `short_slots` — while keeping `values`, `offsets`, `entries`, and `short_slots` all resident simultaneously (~2× memory per column).
    4. `gather_byte_arrays_repeated` (`dictionary.rs:180-186, 956-999`) doesn't read `short_slots` and copies repeated strings serially per row via `copy_bytes_slack` instead of exponential doubling (`copy_within`, as `fill_fixed_width` already does at `dictionary.rs:770-785`).
  - **Eager load:** `ColumnReader::read_pages` (`reader.rs:458-463`), `read_repeated` (`reader.rs:350-355`), and `skip_repeated_pages` (`reader.rs:634-641`) load any `DictionaryState::Pending` page unconditionally before checking whether the next data page is actually `PageEncoding::Dictionary(_)`.
- **Why It Matters:** **Per-chunk (row group) × per dictionary column.** Multi-MiB redundant `memset`s and 2× dictionary memory retention on wide tables, plus wasted dictionary decode when skipping into PLAIN fallback pages.
- **Recommended Fix:**
  1. Preserve high-water `len` on `DictionaryBuffer` buffers (mirroring `ensure_scratch` in `src/page/body.rs:118-123`), only zeroing growth deltas and the small required padding tails (`[entry_count..capacity]` / `DICT_VALUE_PAD`).
  2. Size `prepare_byte_arrays` `values` to `(uncompressed_size - entry_count * 4) + DICT_VALUE_PAD` (proven safe by `check_values_size` at `header.rs:479-483`), and decode materialized byte-array dictionaries directly into `(values, entries)` (or speculatively into `short_slots`/`short_lens`) without staging through `offsets`.
  3. Wire `gather_byte_arrays_repeated` to `short_slots` and use exponential doubling `copy_within` + 8-lane offset blocks.
  4. Defer `load_dictionary` until a `PageEncoding::Dictionary(_)` data page is about to be prepared.
- **Risks / Behavioral Drift:**
  - Keep `self.entry_count = 0` at the start of `prepare_*` so failed loads never expose stale entries, and keep zero allocation when `entry_count == 0` (`an_empty_dictionary_of_very_wide_values_allocates_nothing` at `reader.rs:1207`).
  - Deferring `load_dictionary` means a corrupt dictionary page in a chunk where only PLAIN fallback pages are read won't error (consistent with `reader.rs:491-493`).

---

#### [DONE] Finding #6: Compressed DataPage V2 Copies Already-Uncompressed Levels into `scratch` & Partial Repeated `skip` Eagerly Decompresses Values
- **Category:** Boundary & Abstraction Overhead / Wasteful Data Flow *(Converged across Tracks 2, 7)*
- **Evidence & Call Chain:**
  - `PendingPage::prepare_body` (`src/column/page/prepare.rs:141-177`): line 151 frames and classifies V2 levels **directly from `body`** (zero-copy). Then lines 165–168 resize `buffers.scratch` to the full `self.uncompressed_size` and execute `scratch_levels.copy_from_slice(stored_levels)` solely because `ReadyPage` (`src/column/page/mod.rs:66`) tracks storage with a single `in_scratch: bool`. On `AllValid`/`AllNull` V2 pages, those copied levels are never read again.
  - `ColumnReader::skip_repeated_pages` (`src/column/reader.rs:623-646`): when a `skip` lands partway into a compressed DataPage V2 repeated page (`v2_rows > rows_left`), lines 634–641 eagerly call `load_dictionary` (because `prepare` will overwrite `scratch`), and line 646 calls `ActivePage::skip_repeated` (`src/column/page/mod.rs:741-793`) → `PendingPage::prepare` → `prepare_body`, which copies levels into `scratch`, **decompresses the entire compressed values section**, and runs `ValuesState::begin` — even though `skip_repeated` only walks the uncompressed `repetition_levels` at the front of `body`.
- **Why It Matters:** **Per compressed V2 page** (every non-direct V2 page pays an extra `memcpy` of both level sections + inflated `scratch` footprint), and **per partially-skipped V2 repeated page** (full values decompression + eager dictionary load, defeating V2's uncompressed-levels layout).
- **Recommended Fix:**
  1. Replace `ReadyPage::in_scratch: bool` with a 1-byte `enum BodyStorage { Stored, ScratchWhole, ScratchValues }` (0-byte size change, preserving `size_of::<ActivePage>() <= 208` at `page/mod.rs:489`). For compressed V2 pages, decompress only values into `scratch[..layout.values_size()]` and slice levels directly from `bytes` (`ChunkBytes`).
  2. Allow `ActivePage::skip_repeated` on an unprepared V2 page to frame and walk `RepetitionLevels` directly from stored `bytes` without touching `scratch`, `codecs`, `ValuesState::begin`, or `load_dictionary`, deferring values decompression until a subsequent `read_repeated` reads from that page.
- **Risks / Behavioral Drift:**
  - Multi-step reads of a V2 page with non-trivial levels rely on the documented `ChunkBytes` contract (`src/column/output.rs:11`: same bytes across calls for a chunk).
  - CRC-32 covers the entire stored V2 body (`rep + def + compressed values`); explicitly preserve or document whether partial V2 skip defers CRC check until `read` (matching `reader.rs:491-493`).

---

#### [DONE] Finding #8: `validate_utf8_byte_arrays` Double-Scans Non-ASCII Buffers and Visits Every ASCII Offset Boundary
- **Category:** Redundant Passes & Repeated Work *(Converged across Tracks 5, 7)*
- **Evidence & Call Chain:**
  - `decode_byte_array_slots` (`src/column/layout/byte_array.rs:100-106`) → `validate_utf8_byte_arrays` (`src/column/layout/byte_array.rs:827-844`), called on every UTF-8 `PLAIN`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY` step and UTF-8 dictionary load:
    - Line 829 runs `values.is_ascii()`, scanning up to the first non-ASCII byte and discarding its index.
    - Line 832 then runs `simdutf8::basic::from_utf8(values)` from byte `0` (2× full-buffer scan on any batch containing even one non-ASCII byte near the end).
    - Lines 837–842 iterate over **every** offset in `offsets` checking `(values[pos] & 0xC0) == 0x80`, including the entire ASCII prefix where no continuation byte can exist.
- **Why It Matters:** **Per-step** over all decoded string bytes on any non-ASCII or mixed-ASCII UTF-8 dataset, doubling scan bandwidth and causing L2/L3 re-reads on large steps.
- **Recommended Fix:** Replace `values.is_ascii()` with a word/SIMD scan returning `Option<usize>` for the first non-ASCII byte `k`. If `None`, return `true`. If `Some(k)`, run `simdutf8::basic::from_utf8(&values[k..])` only on the tail and skip offset-boundary checks for `pos < k` (via `partition_point` on the monotonic `offsets` slice).
- **Risks / Behavioral Drift:** Mathematically identical: every byte `< k` is `< 0x80` (valid single-byte UTF-8 and never a multi-byte prefix or continuation byte), and `from_utf8(&values[k..])` rejects `values[k]` being a continuation byte.

---

#### [DONE] Finding #10: Shared Primitive & Fast-Path Drift Across Layers (`varint_end`, `levels_bounded`, `valid_row_index`, `spread_*`)
- **Category:** Dual / Drifted Helpers *(Converged across Tracks 1, 3, 4, 5, 6)*
- **Evidence & Call Chain:**
  1. **SWAR varint skip drift:** `src/metadata/template/compare.rs:357-381` uses an 8-byte SWAR terminator scan (`!u64::from_le_bytes(chunk) & 0x8080_8080_8080_8080`), while `CompactReader::skip_varint` (`src/thrift/skip.rs:282-302`) still uses a byte-by-byte loop with per-byte `marker.byte(Marks::VARINT)` (`Vec::push` per byte) on `chunks_parse`, RG 0 `template_build`, and `extract` skips.
  2. **Missing `levels_bounded` elision in repeated levels:** `src/column/levels.rs:649-690` skips `check_levels` when `(1 << bit_width) == max_level + 1`; `BlockSink::run` (`src/column/repeated.rs:308-346`) omits this check and validates every `ByteRun::Symbols` stretch and `BitPlanes2` unconditionally.
  3. **Bit-by-bit `valid_row_index` & unnecessary `copy_within` in `spread_offsets_in_place`:** `src/column/layout/byte_array.rs:670-731` scans validity 1 bit at a time (duplicating `primitives/bitmap.rs` `bits_at` + `select_bit`), performs an unnecessary `slots.copy_within(dense_start..dense_start + dense_count, covered - dense_count)` (`dst_idx <= src_idx` already holds from `dense_start`), and `spread_offsets` (`byte_array.rs:769-790`) falls back to branch-per-bit scalar spread for all trailing rows once `src_idx + 8 > row_count`.
  4. **Missing `AllNull`/`AllValid` fast paths in `spread_bits` / `spread_values_width`:** Unlike `spread_values::<W>` (`src/primitives/spread.rs:84-90`), `decode_mixed_bit_blocks` (`blocks.rs:148-162`), `spread_bits` (`spread.rs:412-448`), `spread_values_width` (`spread.rs:337-360`), and `spread_values_width_in_place` (`spread.rs:375-401`) lack `valid_count == 0` / `valid_count == row_count` fast paths (e.g., `spread_bits` runs 7 `deposit_bits` LUT lookups per 56 rows on all-null boolean blocks).
- **Why It Matters:** Each site is a hot data-plane or metadata-open loop where an optimization already proven in one sibling never propagated to its counterpart.
- **Recommended Fix:** Move SWAR `varint_len` to `src/primitives/varint.rs` and call `marker.run(len, Marks::VARINT)` in `skip_varint`; share `levels_bounded` with `BlockSink`; add `select_nth_one` to `src/primitives/bitmap.rs` and remove the `copy_within` + add `byte == 0` & tail-window staging in `spread_offsets`; add `valid_count == 0` / `== row_count` fast paths to `spread_bits` and `spread_values_width*`.
- **Risks / Behavioral Drift:**
  - Preserve exact EOF error offsets in `skip_varint` (`start` if `start >= input.len()`, `input.len()` otherwise).
  - Keep unconditional `check_level` on `ByteRun::Repeated` (repeated values are read as full `u8`).
  - `valid_row_index` returns `row_count` when fewer than `valid_index + 1` set bits exist.

---

#### [DONE] Finding #11: Duplicated Page & Repeated Orchestration State Machines (`SlotBuffer` vs `AncestorOutput`, `ActivePage` Preambles, `BatchTarget`)
- **Category:** Dual Implementations & Divergent Paths *(Converged across Tracks 2, 3, 6)*
- **Evidence & Call Chain:**
  1. **`SlotBuffer` vs `AncestorOutput` (`src/column/repeated.rs:647-976`):** `SlotBufferKind::Offsets`, `SlotBuffer::offsets`, and `walk_levels` are `#[cfg(test)]`-only. In production, `SlotBuffer` is only ever constructed for `leaf_validity` (`levels.rs:466`), never passed in `buffers: &mut [B]`, so `WalkBuffer` and `SlotBuffer::{slot_room, limit_cut, finish_offsets}` exist solely for tests. Meanwhile, the two have drifted (`AncestorOutput::limit_cut` guards `cut.limit` with `room < cut.entry_count()`, `SlotBuffer` doesn't; `AncestorOutput::finish_offsets` checks `buffer.len() / 4 > slot_count`, `SlotBuffer` doesn't), and `repeated.rs`'s 800-line proptest suite tests `SlotBuffer` rather than the production `AncestorOutput` impl.
  2. **`ActivePage` prepare/body preamble (`src/column/page/mod.rs:558-793`):** `read`, `read_repeated`, and `skip_repeated` duplicate the same ~35-line prepare + `in_scratch`/`fetch(bytes)` + `skip_pending` sequence. Because `PendingPage::prepare` takes `direct: Option<&mut [u8]>` and returns `Prepared::{Ready, Written, Missing}`, `read_repeated` (line 687) and `skip_repeated` (line 760) carry state-machine `unreachable!()` traps, and uncompressed pages fetch `bytes` twice on their first step (`prepare.rs:111` then `page/mod.rs:635/699/767`).
  3. **`BatchTarget` duplication (`src/column/batch.rs:64-268, 420-513`):** `step` and `repeated_step` (~45 lines each) differ only by `.min(offsets.len())` on `BatchValues::Variable`; `reserve` and `reserve_repeated` (~100 lines each) duplicate header validation and struct construction.
- **Why It Matters:** High maintenance and bug-drift risk across the most complex orchestration layer in `src/column/`, plus an active proptest coverage gap on `AncestorOutput`.
- **Recommended Fix:** Delete `SlotBuffer` and `WalkBuffer` (handle `leaf_validity` directly in `walk_levels_with`, run `repeated.rs` proptests directly against `AncestorOutput`); split `PendingPage::prepare_ready` (no `direct`, eliminating both `unreachable!()`s) from `prepare_or_direct` and factor `ActivePage::resolve_body`; unify `BatchTarget::step`/`repeated_step` and factor shared validation out of `reserve`/`reserve_repeated`.
- **Risks / Behavioral Drift:** Keep `#[inline(never)]` on the cold prepare path (`prepare.rs:102`), preserve `ActivePage::read`'s `direct` fast path, keep `skip_repeated` from flushing `skip_pending`, and preserve `reserve` (`Err(*TooSmall)`) vs `reserve_repeated` (`Stopped::OutputFull`) buffer-sizing contracts.

---

#### [DONE] Finding #16: Oversized `Result<_, ReadError>` + `page_offset: u64` Threaded Through Hot Inner Decode Calls & Per-Run `assert!`s
- **Category:** ABI / Boundary & Validation Overhead *(Track 7)*
- **Evidence & Call Chain:**
  - `BatchTarget::reserve` (`src/column/batch.rs:83-85`) and `reserve_repeated` (`batch.rs:182-184`) already enforce `leaf_nullable && validity.is_none() => Err(ReadError::ValidityMissing)`.
  - Yet `PageLevels::decode` (`src/column/levels.rs:327-359`), `#[inline(never)] decode_nested` (`levels.rs:792-803`), and `repeated_slot_validity` (`src/column/page/mod.rs:364-377`) re-check `target.leaf.as_deref_mut()` and return `Err(ReadError::ValidityMissing)`. That single unreachable error forces 32+ byte `ReadError` and `page_offset: u64` through `decode_nested` (`#[inline(never)]`) and `ReadyPage::decode_*` (repeating `ReadError::page(page_offset, ...)` at 13+ sites instead of once in `ActivePage`).
  - Separately, in `decode_dict_byte_arrays` (`src/column/layout/dictionary.rs:633-650`), every RLE run calls `gather_byte_arrays*` → `byte_array_output_value_count` (`byte_array.rs:62-68`), running 3 release `assert!`s per RLE run (as small as 8 values) on invariants already verified at `BatchTarget::reserve`, and `AncestorSnapshot::capture` (`page/mod.rs:193-194, 408-435`) zeroes 96 bytes (or heap-allocates a `Vec` for `> 8` ancestors) on every repeated variable-width step even when `ancestors.is_empty()`.
- **Why It Matters:** Hidden `sret` stack copies and register pressure on per-step `#[inline(never)]` boundaries (undermining `size_of::<PageReadError>() <= 24` at `src/errors.rs:818-820`), plus per-RLE-run release assertions.
- **Recommended Fix:** Return `Result<SlotValidity<'a>, RleError>` (12-byte error, no `page_offset`) from `PageLevels::decode`/`decode_nested` and `Result<Step, PageReadError>` from `ReadyPage::decode_step`, wrapping `ReadError::page(page_offset, ...)` once at `ActivePage`; hoist `byte_array_output_value_count` to `decode_dict_byte_arrays` entry; skip `AncestorSnapshot::capture` when `ancestors.is_empty()`.
- **Risks / Behavioral Drift:** Preserve `WalkStop::OffsetsLimit => ReadError::OffsetsBeyondLimit` mapping at `ActivePage::read_repeated` / `ColumnReader::read_repeated_pages`.

---

### Part B: Flow-Specific Findings

---

#### [DONE] Finding #1 (Metadata Flow): Optional `dictionary_page_offset` in `LOCATION_FIELDS` Defeats Early Exit on Every Non-Dictionary Column Chunk
- **Category:** Wasteful Data Flow & Scheduling *(Track 1 — verified in `column_chunk.rs`)*
- **Evidence & Call Chain:**
  - `Metadata::extract` (`src/metadata/extract.rs:285-320`) → `column_chunk_decode` (`src/metadata/wire/column_chunk.rs:63-73`) → `column_metadata_decode` (`column_chunk.rs:92-169`).
  - `column_chunk.rs:12-14`: `LOCATION_FIELDS = LOCATION_REQUIRED | (1 << 11)` (field 11 = optional `dictionary_page_offset`).
  - `column_chunk.rs:99-111, 161-163`: early exit requires `seen.contains_all(wanted_fields)`. Whenever field 11 is absent — true for **every** non-dictionary column (`PLAIN`, `DELTA_*`, `BYTE_STREAM_SPLIT`, `RLE`) — bit 11 is never set, so `column_metadata_decode` **never** returns `Ok(true)`.
  - Directly contradicts `src/metadata/extract.rs:64-66`: a `Request::with_location()` call on any non-dictionary chunk walks and skips `statistics` (field 12, nested struct with binary min/max), `encoding_stats` (field 13, list of structs), `bloom_filter_*` (14–15), `size_statistics` (16), and trailing `ColumnChunk` fields (4–7).
- **Why It Matters:** **Per non-dictionary column × per row group** on every `Metadata::extract` call. On analytical tables where 30–70% of columns are non-dictionary numeric/ID/float columns, location-only extraction pays full Thrift skip cost over nested statistics.
- **Recommended Fix:** Clear bit 11 from `wanted_fields` once field 2 (`location.encodings`) is decoded without `PlainDictionary`/`RleDictionary` (or exit once `seen.contains_all(required)` and a field with `id > 11` is encountered in canonical ascending order).
- **Risks / Behavioral Drift:** Check `src/metadata/types.rs:42-49`: some legacy writers emitted a bogus `dictionary_page_offset = 0` on non-dictionary chunks. `Location::start()` already ignores it; verify whether any test expects `Location::dictionary_page_offset() == Some(0)` on non-dictionary chunks before clearing bit 11 based on `encodings`.

---

#### [DONE] Finding #3 (Levels & Repeated Flow): Permanent Misalignment Poisoning in Repeated-Column 64-Entry Block Walks
- **Category:** Wasteful Data Flow & Scheduling *(Track 3 — verified in `rle/bit.rs`)*
- **Evidence & Call Chain:**
  - `walk_levels_with` (`src/column/repeated.rs:1033-1114`) always requests `BLOCK_ENTRY_COUNT_MAX = 64` entries per block. When a `read()` stops mid-block at a row/slot budget, the decoders are left at an arbitrary offset (`E % 8 != 0` on ~87.5% of batch boundaries). Subsequent 64-entry blocks (a multiple of 8) preserve that non-zero offset **permanently** for the entire remaining bit-packed run.
  - **`BitRleDecoder::decode_word` (`src/encoding/rle/bit.rs:207-237`):** The bit-packed fast path requires `self.bit_offset == 0 && count == 64` (line 222). Whenever `bit_offset != 0`, every 64-entry block falls through to `decode_bits` (line 235) → `BitCursor::new` → `#[inline(never)] push_bits_streaming::<true>` (`src/primitives/bitmap.rs:295-361`), computing and discarding popcounts and byte-flushing to `[0u8; 8]`.
  - **`ByteRleDecoder::walk_runs` (`src/encoding/rle/byte.rs:278-313`):** Whenever `core.offset != 0`, every 64-entry block splits into 3 emissions (`walk_partial_group` + `7` full groups missing the 16-byte `walk_full_groups_2bit` loop + `walk_partial_group`), unpacking every straddling 8-value group **twice** and running scalar bit-plane packing on both tails.
- **Why It Matters:** Affects ~87.5% of multi-batch repeated reads on the two most common repeated Parquet layouts (`LIST<T>` 1-bit rep, `LIST<optional T>` 1-bit rep + 2-bit def), penalizing every 64-entry block for thousands of entries.
- **Recommended Fix:** Handle `BitRunKind::BitPacked` for any `bit_offset` and `count <= 64` in `BitRleDecoder::decode_word` via an unaligned `u64` + 1-byte load (`pos + 9 <= input.len()`) and shift/mask; for `ByteRleDecoder`, add an unaligned 64-entry 2-bit word load (16 bytes + 1–2 trailing bytes shifted by `offset * 2`) or take one short aligning block (`8 - def_offset`) at walk start.
- **Risks / Behavioral Drift:** Bounds checks on `pos + 9 <= input.len()` (1-bit) and truncated final groups (2..8-bit) must fall back cleanly to the tail path without over-reading `input`.

---

#### [DONE] Finding #7 (Page & Codec Flow): `BrotliAllocator::alloc_cell` Truncates Reused Buffers, Re-Introducing Multi-MiB Ring-Buffer Zero-Fills
- **Category:** Boundary & Zeroing Overhead *(Track 2 — verified in `page/codec.rs`)*
- **Evidence & Call Chain:**
  - `Codecs::decompress` (`src/page/codec.rs:104`) → `decompress_brotli` (`codec.rs:473-518`) → `BrotliAllocator::alloc_cell` (`codec.rs:436-464`).
  - Lines 461–462 execute `buffer.truncate(len); buffer.resize(len, T::default());` directly beneath a comment (lines 457–460) explaining that zero-filling a ring buffer per page costs more than decoding an incompressible page. Whenever a smaller page (dictionary page, trailing page, or smaller column sharing `Codecs`) borrows a larger cached buffer, `truncate(len)` shrinks `len`, forcing the next full-size page's `resize(len, T::default())` to re-zero up to 16 MiB.
  - Lines 442–452 also scan `self.0` twice unconditionally (`fitting` and `largest`) instead of `.or_else(...)`.
- **Why It Matters:** **Per Brotli page** whenever page sizes vary across a chunk or across columns sharing `Codecs`.
- **Recommended Fix:** Change `BrotliBuffer<T>` to `{ buf: Vec<T>, len: usize }`, keeping `buf.len()` at its high-water mark (`if buf.len() < len { buf.resize(len, T::default()); }`) and slicing `&self.buf[..self.len]` in `SliceWrapper`/`SliceWrapperMut` without ever calling `truncate`.
- **Risks / Behavioral Drift:** None (`BrotliBuffer` is private to `src/page/codec.rs`).

---

#### [DONE] Finding #9 (Fixed & Boolean Value Flow): `BitRleDecoder::walk_runs` Hardcodes `push_bits::<true>`, Wasting Popcounts on `RLE` `BOOLEAN`
- **Category:** Redundant Passes & Repeated Work *(Track 4 — verified in `rle/bit.rs`)*
- **Evidence & Call Chain:**
  - `RleBooleanCursor::decode_step` (`src/column/page/values/rle_boolean.rs:111-115`) → `BitRleDecoder::decode_bits` (`src/encoding/rle/bit.rs:246-262`) → `BitRleDecoder::walk_runs` (`rle/bit.rs:187`) → `BitCursor::push_bits::<true>` (`src/primitives/bitmap.rs:281-361`).
  - `BitCursor::push_bits<const COUNT_ONES: bool>` (`bitmap.rs:272-273`) was explicitly parameterized to skip popcounts for value bitmaps, yet `walk_runs` hardcodes `true` and `RleBooleanCursor` (plus `decode_word` at `rle/bit.rs:235`) discards the returned count.
- **Why It Matters:** **Per-64-bit-word** wasted `count_ones()` + reduction on every bit-packed run of every `RLE` `BOOLEAN` column.
- **Recommended Fix:** Parameterize `BitRleDecoder::walk_runs<const COUNT_ONES: bool>` and use `COUNT_ONES = false` in `RleBooleanCursor::decode_step` and `decode_word`, keeping `COUNT_ONES = true` for definition levels.
- **Risks / Behavioral Drift:** None.

---

#### [DONE] Finding #12 (Metadata Flow): `Metadata::new` Copies and Retains Dead Raw Schema Bytes in Every File's `Metadata::footer`
- **Category:** Wasteful Data Flow & Memory Retention *(Track 1)*
- **Evidence & Call Chain:**
  - `open` (`src/metadata/open.rs:97-102`) → `file_metadata::decode` (`src/metadata/wire/file_metadata.rs:56-72, 127-151, 208-221`) → `Metadata::new` (`src/metadata/file.rs:44-58`).
  - Even when `Schema::footer_prefix` already stores `footer[..prefix_len]` (or `resume_after_shared_schema` skipped `0..prefix_len`), `Metadata::new` (`file.rs:46`) executes `footer: footer.into()`, copying and retaining the entire schema prefix in every file's `Metadata`. Every subsequent reader accesses only offsets `>= prefix_len`.
- **Why It Matters:** On wide tables (5,000–10,000 columns, ~150–300 KiB schema prefix), wastes ~25–50% of `Metadata::footer` copy bandwidth per `open` and ~150–300 MiB RAM per 1,000 cached files.
- **Recommended Fix:** Record `prefix_len: u32` in `Footer` when fields 1–2 precede the rest; copy only `&footer[prefix_len as usize..]` into `Metadata::footer` and subtract `prefix_len` from stored offsets.
- **Risks / Behavioral Drift:** Add `self.footer_prefix_len` back to `FooterError` offsets on cold error paths so diagnostics remain relative to `footer_offset` (`file.rs:145-146`). Non-canonical footers where `row_groups` precede `schema` keep `prefix_len = 0`.

---

#### [DONE] Finding #13 (Metadata Flow): Template `Run::pass` Never Promotes Matching `alternate` & `stepped_end` Re-Discovers Known Variables
- **Category:** Broken Reuse & Redundant Passes *(Track 1)*
- **Evidence & Call Chain:**
  - **No promotion (`src/metadata/template/mod.rs:542-574`):** After a single outlier row group parks healthy template A into `alternates` and installs outlier B in `primary`, `Run::pass` takes `alternates: &'a [Template]` (immutable). On RG 2..N, every chunk fails `matched_end(primary)`, chases an extra cache line into `alternates`, and succeeds — permanently doubling `matched_end` work and risking eviction of A on the next miss (unlike `try_step` at `mod.rs:356-368`, which *does* swap).
  - **Re-discovery (`src/metadata/template/compare.rs:124-182, 240-250`):** `stepped_end` starts at `template_offset = 0` and ignores `template.variables()`, re-hitting and re-discovering every already-known varying field via `step_over` (including calling both `varint_end` at line 240 and `binary_end` at line 247 on the same template binary), consuming `RESYNC_COUNT_MAX = 8` slots, and deduplicating them back in `variables_add`.
- **Why It Matters:** Doubles template comparison cost for `O(remaining_row_groups)` per outlier column, and multiplies slow-path cost by `O(known_variables)` during learning and shape misses.
- **Recommended Fix:** Pass `&mut [Template]` to `Run` and promote `alternate` to `primary` on hit (or after 2 consecutive hits to avoid thrashing on strict A/B alternation); drive `stepped_end` over `template.variables()` like `matched_end` and decode template binary length once in `step_over`.
- **Risks / Behavioral Drift:** Preserve `Stepped::integer_grew` detection when `template.variable_count == 0`.

---

#### [DONE] Finding #14 (Fixed & Conversion Value Flow): `BYTE_STREAM_SPLIT` Decimal Triple-Staging & Fixed-Width `convert_decimals` Per-Value Overhead
- **Category:** Redundant Passes & Boundary Overhead *(Track 4)*
- **Evidence & Call Chain:**
  - `SplitCursor::decode_step` (`src/column/page/values/split.rs:118-137`) → `decode_converted_slots` (`src/column/layout/convert.rs:93-112`) → `decode_mixed_fixed_blocks` (`blocks.rs:54-94`) → `convert_split_decimals` (`convert.rs:168-187`):
    1. Calls scalar `decode_byte_stream_split_width` even for `stored_width` in `{2, 4, 8, 16}`, bypassing SIMD `decode_byte_stream_split::<W>` (73.8% faster at `W = 16`, `byte_stream_split.rs:41`).
    2. Repeats runtime divisions (`check_width_streams`, `decode_width_values`) every 128/64 values.
    3. When nullable, zeroes 16 KiB + 4 KiB (`[0_u8; 128 * 32]` at `convert.rs:178`) and performs **3 memory passes** (split → 4 KiB → 16 KiB → spread).
  - `convert_decimals::<16 | 32>` (`convert.rs:508-530, 572-638`): runs `src.get(start..).and_then(<[u8]>::first_chunk::<SIZE>)` per value despite `assert_eq!(src.len(), outputs.len() * value_size)` proving all but the last `<= 15`/`31` values have a full window; and calls `select_unpredictable(value_size <= 8, ...)` (lines 588–590) inside the fixed-width loop, preventing LLVM from hoisting loop-invariant `value_size`.
- **Why It Matters:** **Per-value** overhead on all `FIXED_LEN_BYTE_ARRAY` and `BYTE_STREAM_SPLIT` `Decimal128`/`Decimal256` columns.
- **Recommended Fix:** Dispatch `stored_width` in `{2, 4, 8, 16}` (or fuse split-decode + BE-to-LE sign extension directly from stream slices into `[u8; 16|32]`); split `convert_decimals` into bulk + `<= 31`-element tail and hoist `value_size <= 8` / `<= 16` out of the fixed-width loop (keeping `select_unpredictable` only for variable-width `BYTE_ARRAY` decimals).
- **Risks / Behavioral Drift:** Verify two's-complement sign extension across all `stored_width` in `1..=32` and `bulk_count` boundary when `src.len() < SIZE`.

---

#### [DONE] Finding #15 (Levels & Repeated Flow): Per-64-Entry `BitCursor` Churn, Duplicate `ge_mask`/`slots`, Missing Bulk-Run Paths & Per-Parent Bounds Checks in `repeated.rs`
- **Category:** Redundant Passes & Wasteful Data Flow *(Track 3)*
- **Evidence & Call Chain:**
  - `walk_levels_with` (`src/column/repeated.rs:1033-1114`) calls `append_validity` (`repeated.rs:484-506`) → `write_word_bits` (`src/primitives/bitmap.rs:373-379`), constructing and byte-flushing a fresh `BitCursor` every 64 entries for leaf + every validity ancestor (unlike `decode_nested` at `levels.rs:806-843`, which holds up to 8 persistent `BitCursor`s).
  - Per 64-entry block, `blocks.slots(leaf.slot)` is computed twice (`repeated.rs:1051, 757`) and popcounted twice (`489, 1089`), and `blocks.definition.ge_mask(leaf.definition_level_max)` is computed twice (`764, 1091` — two out-of-line 64-byte SWAR scans when `def_max >= 4`).
  - Neither `walk_levels_with` nor `RepetitionLevels::skip_rows` (`src/column/levels.rs:150-183`) has a bulk-run fast path when streams are in long repeated runs (e.g., 10,000-element lists or all-null/empty lists).
  - `append_offsets` (`repeated.rs:534-576`) pre-slices `dst` only on `child_count == 0`; the general path calls `write_offset(offsets, index, ...)` per parent (emitting a bounds check per list row) and has no `masks.parents == masks.children` 1-to-1 ramp fast path.
  - Also in `PendingPage::frame` (`prepare.rs:233-248`) + `decode_repeated_step`/`skip_repeated` (`page/mod.rs:177-184, 773-780`), `RepetitionLevels::next_level_is_zero` clones and decodes the first RLE run 2–3× per V2 repeated page and discards the primed state.
- **Why It Matters:** Multiplied across every 64-entry block and every list row of repeated columns.
- **Recommended Fix:** Keep persistent `BitCursor`s across `walk_levels_with` and reuse `leaf_slots`/`leaf_valid` masks; add bulk repeated-run fast paths in `walk_levels_with` and `skip_rows`; pre-slice `dst` + add `parents == children` ramp in `append_offsets`; prime/validate V2 first repetition level once in `frame`.
- **Risks / Behavioral Drift:** Flush `BitCursor`s before any return/error/`rewalk_repeated_step`; keep `check_level` and `OFFSET_MAX` bounds in bulk-run paths; preserve V1 cross-page row continuation behavior.

---

#### [DONE] Finding #17 (Fixed & Conversion Value Flow): Runtime Divisions in `FixedGatherWidth`, Missing `W = 2` Dict Path & Per-Vector/Block Stack Re-Zeroing
- **Category:** Redundant Work *(Track 4)*
- **Evidence & Call Chain:**
  - `FixedGatherWidth` (`src/column/layout/dictionary.rs:271-294, 725-731, 808-809`) discards `DictionaryBuffer`'s power-of-two mask, calling `power_of_two_entry_count(dict, width)` (runtime `%` + `/`) on **every RLE run** and **every 512-row block**; `decode_dict_emit` (`dictionary.rs:571`) divides `dst.len() / w`; `decode_dict_fixed_slots` (`dictionary.rs:497-521`) omits `W = 2` (float16 / `FLBA(2)`).
  - `AlpDecoder::decode_range` (`src/encoding/alp.rs:874`) zeroes `[T::Int::default(); 128]` (512 B–1 KiB) on **every 1,024-element ALP vector** (unlike `DeltaDecoder`, which hoisted `deltas` above its miniblock loop).
  - Nullable `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY` decimals re-zero `lengths` (2 KiB, `convert.rs:226`) or `LengthBlocks` (4 KiB, `convert.rs:319`) per 16 KiB block and `deltas` (512 B, `delta_binary_packed.rs:335`) per 512-value chunk.
- **Why It Matters:** Per-RLE-run divisions on non-{4,8,16} fixed-width dictionaries (e.g., `Decimal256`, `FLBA(2)`) and linear stack-zeroing overhead in ALP & delta decimals.
- **Recommended Fix:** Store precomputed `mask: usize` on `FixedGatherWidth`, pass `slot_count` into `decode_dict_emit`, add `2 => FixedGather::<2>`, hoist `tile` into `AlpDecoder::decode`, and hoist `lengths`/`LengthBlocks` out of the per-block decimal closure.
- **Risks / Behavioral Drift:** None.

---

#### [DONE] Finding #18 (Metadata & Primitives): Unreserved `Marks` on RG 0, Recursive `column_orders` Skip & `bitpack.rs` Monomorphization Bloat
- **Category:** Allocations / Code Size *(Tracks 1, 6)*
- **Evidence & Call Chain:**
  - `Templates::new` (`src/metadata/template/mod.rs:182-196`) leaves `marks.mask` and `marks.binaries` at capacity 0 despite reserving `self.columns` on RG 0 (`mod.rs:255-260`), causing ~15–20 geometric reallocations on wide multi-RG tables.
  - `Pass::field(7)` (`src/metadata/wire/file_metadata.rs:190-194`) skips `column_orders` via `skip_list` → 2 nested `skip_struct` calls per column (20,000 recursive calls on a 10,000-column table on every `open`).
  - `src/primitives/bitpack.rs:17-347` monomorphizes **103** `unpack_groups_*` loops (including 32 `unpack_groups_widened::<1..=32>` loops duplicating `unpack_groups_u32` solely to `.map(u64::from)`), plus identical `extract_lane` / `extract_lane_u64` helpers.
- **Why It Matters:** Wide-table `open` latency/allocations and `.text` / icache footprint.
- **Recommended Fix:** Pre-reserve `Marks` on RG 0 bounded by `(footer_size_left / row_group_count).min(mask_size_max)`; fast-path canonical 3-byte `[0x1C, 0x00, 0x00]` `TypeDefined` `ColumnOrder` entries in `Pass::field(7)`; unify `extract_lane`/`extract_lane_u64` and benchmark staging `unpack_groups_u64` (`W <= 32`) through `unpack_groups_u32`.
- **Risks / Behavioral Drift:** Preserve exact `open` error semantics on malformed `column_orders` (count/union validation stays deferred to `Metadata::column_orders()`); A/B benchmark `delta_i64` and `alp_f64` before removing `unpack_groups_widened`.

---

## 4. Suggested Execution Order

### (a) High-Leverage Quick Wins (Low Effort, Immediate Measurable Gains)
- [x] **Finding #1** (`column_chunk.rs`): Fix `LOCATION_FIELDS` early exit on non-dictionary column chunks.
- [x] **Finding #7** (`page/codec.rs`): Stop `BrotliAllocator::alloc_cell` from truncating reused ring buffers.
- [x] **Finding #9** (`rle/bit.rs`, `rle_boolean.rs`): Parameterize `BitRleDecoder::walk_runs<const COUNT_ONES: bool>` to skip popcounts on `RLE` `BOOLEAN`.
- [x] **Finding #3 (part 1)** (`rle/bit.rs`): Make `BitRleDecoder::decode_word` handle arbitrary `bit_offset` without falling back to `BitCursor` / `push_bits_streaming`.
- [x] **Finding #8** (`byte_array.rs`): Single-pass non-ASCII scan + tail `simdutf8` / offset-boundary check in `validate_utf8_byte_arrays`.
- [x] **Finding #10** (`primitives/varint.rs`, `thrift/skip.rs`, `repeated.rs`, `byte_array.rs`, `primitives/spread.rs`): Propagate SWAR `varint_len`, `levels_bounded`, word-level `select_nth_one`, and `spread_bits`/`spread_values_width` fast paths.
- [x] **Finding #17** (`dictionary.rs`, `alp.rs`, `convert.rs`): Precompute `FixedGatherWidth::mask`, add `W = 2`, hoist `AlpDecoder` `tile` & delta-decimal staging buffers.

### (b) Foundational Refactors (Ordered by Dependencies)
- [x] **Finding #11 (Stage 1 — Prerequisite cleanup):**
  - [x] Split `PendingPage::prepare_ready` from `prepare_or_direct` and factor `ActivePage::resolve_body` (*unlocks clean implementation of Finding #6*).
  - [x] Delete `SlotBuffer` / `WalkBuffer` and migrate `repeated.rs` proptests to `AncestorOutput` (*unlocks safe optimization of Findings #3 part 2 and #15 with full proptest coverage*).
- [x] **Finding #2** (`levels.rs`, `blocks.rs`, `dictionary.rs`, `reader.rs`): Collapse `SlotValidity::AllValid`/`AllNull` in `PageLevels::decode` (guarding `plain.rs:224-227`), move 16 KiB `dense_staging` and 2048B-aligned `IndexBuf` onto `ReaderStorage` via `ValuesBuffers`, and skip single-block `count_ones_bits`.
- [x] **Finding #6** (`prepare.rs`, `page/mod.rs`, `reader.rs`): Introduce `BodyStorage::{Stored, ScratchWhole, ScratchValues}` to eliminate V2 level copies into `scratch`, then make V2 `skip_repeated` walk uncompressed repetition levels directly without decompressing values or loading dictionaries.
- [x] **Finding #5** (`dictionary.rs`, `reader.rs`): High-water `DictionaryBuffer` reuse, direct byte-array dictionary loading, `short_slots` + doubling in `gather_byte_arrays_repeated`, and lazy `load_dictionary`.
- [x] **Finding #4** (`delta_byte_array/mod.rs`, `dictionary.rs`, `page/mod.rs`, `reader.rs`): Cache `value_size_left` on `DeltaByteArrayState`, report chunk-level `needed` in `decode_dict_byte_arrays`, and bound per-step level decodes on `ValuesLayout::Variable`.
- [x] **Finding #15 & #3 (part 2)** (`repeated.rs`, `rle/byte.rs`, `levels.rs`):
  - [x] Persistent `BitCursor`s, mask reuse, 2-bit alignment, bulk repeated-run `skip_rows`, V2 `next_level_is_zero` dedupe, and pre-sliced `append_offsets` + 1-to-1 ramp.
  - [x] Bulk repeated-run fast path inside `walk_levels_with` (`src/column/repeated.rs`) when both rep and def streams are in long repeated runs.
- [x] **Finding #12 & #13** (`metadata/`): Strip dead schema prefix from `Metadata::footer`, promote matching `alternate` templates in `Run::pass`, and drive `stepped_end` over `template.variables()`.
- [x] **Finding #14 & #16** (`convert.rs`, `levels.rs`, `page/mod.rs`): Fused/SIMD `BYTE_STREAM_SPLIT` decimals + hoisted fixed-width `convert_decimals`; narrow inner decode error types (`RleError`/`PageReadError`) to stop threading `ReadError` + `page_offset: u64` through hot inner functions.
- [x] **Finding #18** (`metadata/`, `primitives/bitpack.rs`):
  - [x] Pre-reserve `Marks` on RG 0, canonical `column_orders` fast-skip, and unify `extract_lane`/`extract_lane_u64`.
  - [x] Benchmarked `[u32; 128]` staging vs `unpack_groups_widened::<1..=32>` (`audit-fix-18-bitpack` against `66664ef`, 6 paired rounds, scan drift ≤ 0.3%): **0 faster, 14 slower** (`double_alp/read` +45.1%, `double_alp_exceptions/read` +39.8%, `int64_delta_sorted/read` +49.1%, `int64_delta_nullable_half/read` +18.8%). Reverted staging and retained `unpack_groups_widened`.
