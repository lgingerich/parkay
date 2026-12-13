# `parkay-arrow` Performance & Boundary Notes

Baseline end-to-end measurements for `crates/parkay-arrow/` (`ParquetRecordBatchReaderBuilder` over sans-I/O `RowGroupDecoder`) against `arrow-rs`'s `parquet` crate (`60.2.0`) via `cargo bench -p parkay-arrow --bench arrow_read -- --quick`.

## Zero-Copy Boundary Cost Model

- **Zero buffer copies across the `parkay` → Arrow boundary:** `parkay-arrow` allocates 64-byte-aligned `arrow_buffer::MutableBuffer`s directly, hands their raw slices to `parkay::column::ColumnReader`, truncates to the written byte count, freezes via `Buffer::from(MutableBuffer)` in O(1), and wraps them into Arrow arrays through `crates/parkay-arrow/src/unchecked.rs`.
- **Single-pass validation:** `parkay` already validates UTF-8 (`simdutf8`), monotonic offsets, view descriptors, dictionary bounds, and bitmap lengths while decoding. `crates/parkay-arrow/src/unchecked.rs` isolates the crate's only `unsafe` blocks around Arrow's `*_unchecked` array constructors, guarded by O(1) structural assertions in all builds and `#[cfg(debug_assertions)]` `ArrayData::validate_full()` checks in debug/test builds.
- **Single-driver ancestor ownership:** Each nested/repeated ancestor (`Struct`, `List`, `LargeList`, `ListView`, `LargeListView`, `FixedSizeList`, `Map`) is assigned to exactly one projected leaf column in `ArrowSchemaPlan`, so non-driver sibling leaves skip ancestor validity/offset materialization.
- **Adaptive per-leaf buffer sizing (`BatchSizing`):** After the first batch in a row group, each `LeafRuntime` seeds the next batch's initial slot count (for repeated columns) and variable-data byte capacity (with 12.5% headroom, progressive doubling up to 2 MiB for `BinaryLayout::View`), eliminating steady-state `OutputFull` reallocations and 2 MiB over-zeroing on modest batches.
- **4-stage pruning & late materialization (`RowFilter`):** Evaluates row-group statistics (zero I/O) → Bloom filters (`Eq`/`In`) → page indexes (`ColumnIndex` + `OffsetIndex`, bypassing both `Exclude` and `AllMatch` pages) → row-level `ColumnReader::filter`/`filter_indexed` on filter columns only, short-circuiting empty row groups before fetching or decoding projected columns, and emitting full `batch_size` output batches via `read_selected_indexed`.

## Initial Benchmark Results (`arrow_read`, `--quick`, `batch_size = 8192`)

| Workload | `parkay-arrow` | `arrow-rs` 60.2.0 | Ratio (`arrow-rs / parkay-arrow`) |
|---|---:|---:|---:|
| `flat_numeric_zstd` (100k rows: `Int64`, nullable `Float64`, `Int32`, Zstd) | 1.61 ms (62.1 Melem/s) | 1.76 ms (56.8 Melem/s) | **1.09× faster** |
| `nullable_utf8_and_view` (100k rows: nullable `Utf8` + `Utf8View`, Snappy, PLAIN) | 2.54 ms (39.3 Melem/s) | 2.00 ms (50.1 Melem/s) | 0.78× (follow-up) |
| `dictionary_preserved` (100k rows: `Dictionary(Int32, Utf8)`, 128 values, Snappy) | **97.2 µs** (1.03 Gelem/s) | 205.1 µs (487.6 Melem/s) | **2.11× faster** |
| `nested_list_struct` (25k rows: `List<Struct<Int32, Utf8View>>`, Snappy, V2) | 915.9 µs (27.3 Melem/s) | 781.9 µs (32.0 Melem/s) | 0.85× (follow-up) |
| `wide_100_project_3` (50k rows × 100 `Int64` cols, project 3, Snappy) | 855.8 µs (58.4 Melem/s) | 893.1 µs (56.0 Melem/s) | **1.04× faster** |
| `selective_filter_1pct` (100k rows, 4 RGs, page indexes, 1% selectivity, non-projected filter cols) | **153.3 µs** (652.5 Melem/s) | 737.8 µs (135.5 Melem/s) | **4.81× faster** |

## Notable Wins & Follow-up Targets

- **Adaptive buffer sizing win (~20 LOC in `array/leaf.rs` + `decoder.rs`):** Cutting repeated `OutputFull` reallocs and 2 MiB view over-zeroing improved `nullable_utf8_and_view` by **-7.2%** (`2.74 ms → 2.54 ms`) and `nested_list_struct` by **-4.4%** (`960 µs → 916 µs`).
- **Dictionary preservation (`2.11×`) & selective pushdown (`4.81×`):** Decoding narrow dictionary codes (`u8`/`u16`/`u32`) directly from `parkay` and evaluating predicates natively on compressed/indexed chunks before materializing surviving rows deliver large end-to-end wins over `arrow-rs`.
- **Follow-up profiling targets (deferred out of Step 3):**
  1. `nullable_utf8_and_view` (2.54 ms vs 2.00 ms): `MutableBuffer::from_len_zeroed` zeroes entire per-batch string/view buffers before `parkay` overwrites them, and `parkay`'s PLAIN `Utf8`/`Utf8View` decode + UTF-8 check can be profiled against `arrow-rs`'s `ByteViewArrayDecoderPlain` (which appends without upfront zeroing).
  2. `nested_list_struct` (916 µs vs 782 µs): combines the `Utf8View` zeroing overhead above with per-batch `MutableBuffer` allocation for repeated slots.
