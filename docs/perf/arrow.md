# `parkay-arrow` Performance & Boundary Notes

Baseline end-to-end measurements for `crates/parkay-arrow/` (`ParquetRecordBatchReaderBuilder` over sans-I/O `RowGroupDecoder`) against `arrow-rs`'s `parquet` crate (`60.2.0`) via `cargo bench -p parkay-arrow --bench arrow_read -- --quick`.

## Zero-Copy Boundary Cost Model

- **Zero buffer copies across the `parkay` → Arrow boundary:** `parkay-arrow` allocates 64-byte-aligned `arrow_buffer::MutableBuffer`s directly, hands their raw slices to `parkay::column::ColumnReader`, truncates to the written byte count, freezes via `Buffer::from(MutableBuffer)` in O(1), and wraps them into Arrow arrays through `crates/parkay-arrow/src/unchecked.rs`.
- **Single-pass validation:** `parkay` already validates UTF-8 (`simdutf8`), monotonic offsets, view descriptors, dictionary bounds, and bitmap lengths while decoding. `crates/parkay-arrow/src/unchecked.rs` isolates the crate's only `unsafe` blocks around Arrow's `*_unchecked` array constructors, guarded by O(1) structural assertions in all builds and `#[cfg(debug_assertions)]` `ArrayData::validate_full()` checks in debug/test builds.
- **Single-driver ancestor ownership:** Each nested/repeated ancestor (`Struct`, `List`, `LargeList`, `ListView`, `LargeListView`, `FixedSizeList`, `Map`) is assigned to exactly one projected leaf column in `ArrowSchemaPlan`, so non-driver sibling leaves skip ancestor validity/offset materialization.
- **Adaptive per-leaf buffer sizing (`BatchSizing`):** After the first batch in a row group, each `LeafRuntime` seeds the next batch's initial slot count (for repeated columns) and variable-data byte capacity (with 12.5% headroom, progressive doubling up to 2 MiB for `BinaryLayout::View`), eliminating steady-state `OutputFull` reallocations and 2 MiB over-zeroing on modest batches.
- **4-stage pruning & late materialization (`RowFilter`):** Evaluates row-group statistics (zero I/O) → Bloom filters (`Eq`/`In`) → page indexes (`ColumnIndex` + `OffsetIndex`, bypassing both `Exclude` and `AllMatch` pages) → row-level `ColumnReader::filter`/`filter_indexed` on filter columns only, short-circuiting empty row groups before fetching or decoding projected columns, and emitting full `batch_size` output batches via `read_selected_indexed`.

## Benchmark Results (`arrow_read`, `--quick`, `batch_size = 8192`)

Measured on Apple Silicon (`main`, `cargo bench -p parkay-arrow --bench arrow_read -- --quick`):

| Workload | `parkay-arrow` | `arrow-rs` 60.2.0 | Ratio (`arrow-rs / parkay-arrow`) |
|---|---:|---:|---:|
| `flat_numeric_zstd` (100k rows: `Int64`, nullable `Float64`, `Int32`, Zstd) | **1.65 ms** (60.6 Melem/s) | 1.85 ms (54.1 Melem/s) | **1.12× faster** |
| `nullable_utf8_and_view` (100k rows: nullable `Utf8` + `Utf8View`, Snappy, PLAIN) | **1.84 ms** (54.4 Melem/s) | 2.04 ms (49.0 Melem/s) | **1.11× faster** |
| `dictionary_preserved` (100k rows: `Dictionary(Int32, Utf8)`, 128 values, Snappy) | **95.2 µs** (1.05 Gelem/s) | 218.4 µs (457.9 Melem/s) | **2.29× faster** |
| `nested_list_struct` (25k rows: `List<Struct<Int32, Utf8View>>`, Snappy, V2) | **628.5 µs** (39.8 Melem/s) | 818.1 µs (30.6 Melem/s) | **1.30× faster** |
| `wide_100_project_3` (50k rows × 100 `Int64` cols, project 3, Snappy) | **888.6 µs** (56.3 Melem/s) | 943.9 µs (53.0 Melem/s) | **1.06× faster** |
| `selective_filter_1pct` (100k rows, 4 RGs, page indexes, 1% selectivity, non-projected filter cols) | **158.7 µs** (630.3 Melem/s) | 763.1 µs (131.1 Melem/s) | **4.81× faster** |

## Notable Wins & Complexity Cost

- **Adaptive buffer sizing (~20 LOC in `array/leaf.rs` + `decoder.rs`):** Cutting repeated `OutputFull` reallocs and 2 MiB view over-zeroing improved `nullable_utf8_and_view` by **-7.2%** (`2.74 ms → 2.54 ms`) and `nested_list_struct` by **-4.4%** (`960 µs → 916 µs`).
- **Zero-copy `PLAIN` `ViewBuffer` (`BinaryLayout::View`):** Referencing decompressed page buffers directly instead of copying out-of-line string bytes brought `nullable_utf8_and_view` from `2.54 ms` down to `1.94 ms` and `nested_list_struct` from `916 µs` down to `701 µs`.
- **Branchless `pack_byte_view` + `SPREAD_PACKED` `spread_views_in_place` + single-pass dictionary `view_templates` (~45 LOC net in `crates/parkay/src/column/layout/{byte_array.rs, dictionary/buffer.rs}`, zero `unsafe`):**
  - Replaced variable-length `copy_from_slice` in `decode_plain_byte_views_zero_copy` and dictionary view template packing with a branch-free 16-byte load + `(1_u128 << (len * 8)) - 1` mask when 16 bytes of slack exist.
  - Replaced the bit-by-bit reverse loop in `spread_views_in_place` with 8-lane `SPREAD_PACKED` (`0xFF` `copy_within`, `0x00` fill, branchless mixed scatter).
  - Fused `view_templates` construction into `DictionaryBuffer::load_byte_arrays`'s single pass over dictionary entries (deleting the separate `populate_view_templates` pass).
  - End-to-end impact: **`nullable_utf8_and_view` `1.94 ms → 1.84 ms` (-5.2%, now 1.11× faster than `arrow-rs`)** and **`nested_list_struct` `700.7 µs → 628.5 µs` (-10.3%, now 1.30× faster than `arrow-rs`)**.
- **Dictionary preservation (`2.29×`) & selective pushdown (`4.81×`):** Decoding narrow dictionary codes (`u8`/`u16`/`u32`) directly from `parkay` and evaluating predicates natively on compressed/indexed chunks before materializing surviving rows deliver large end-to-end wins over `arrow-rs`.
