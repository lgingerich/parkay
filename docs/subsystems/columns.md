# Column reads (`src/page/`, `src/kernel/`, `src/column/`)

> **Status: complete (2026-11-28).** Step 2 of the order of work in `docs/design.md` is built, benchmarked, and differentially fuzzed against `arrow-rs`. The cost sketch and all measurements are in [`docs/perf/column-read.md`](../perf/column-read.md).

What this phase adds: given the bytes of one column chunk, the core splits them into pages, verifies and decompresses them, and decodes flat columns into buffers the caller owns. The one canonical read path is the point of the phase; the public API below is the thinnest surface that exposes it.

The phase is built in small increments. Each one is profiled and measured against its floor before the next begins.

## Where this stands

| Piece | State |
|---|---|
| Page-header decoder (`src/page/wire/`), for every page type | Built |
| Page framing checks: sizes, value counts, a page inside its chunk, `Limits::page_size_max` | Built |
| Reading and skipping required `INT32`, `INT64`, `FLOAT`, `DOUBLE`, PLAIN and uncompressed, version 1 and 2 pages | Built, at the copy floor |
| Snappy (`snap`), Zstd (`zstd`), LZ4 raw (`lzzzz`), and LZ4 in the Hadoop framing (with legacy raw-block fallback), behind one slice-based codec interface, with `Codecs`; a page that fits the batch decompressed straight into it; a skipped page never decompressed | Built, measured at the codecs' floors |
| Page CRC-32 checksum verification (`crc32fast`) with `ReadOptions` (on by default); skipped pages never hashed | Built |
| Compile-time checks that the reader, `Codecs`, `ReadOptions`, and the metadata can move between threads | Built |
| Short input reported as the byte range still needed | Built |
| Tests through the public API against arrow-rs (`tests/integration/`), and the output wrapped as an Arrow array without a copy | Built |
| Benchmark target `column`, against arrow-rs, a copy floor, and decompression floors | Built |
| Nullable flat fixed-width columns (`INT32`, `INT64`, `FLOAT`, `DOUBLE`, PLAIN, V1 & V2, all codecs, skipping): 1-bit RLE/bit-packed levels to Arrow validity bitmap, dense-to-row spreading, validity + null count in `ColumnOutput` / `Progress` | Built, measured against arrow-rs |
| PLAIN `BYTE_ARRAY` columns (required & nullable, V1 & V2, all codecs, skipping): 32-bit offsets in `ColumnOutput`, `Stopped::OutputFull { needed }`, UTF-8 validation (`simdutf8`) in `ReadOptions`, zero-copy Arrow `StringArray` / `BinaryArray` handoff | Built, measured 1.4–19.8x vs arrow-rs |
| Dictionaries and dictionary codes (`RLE_DICTIONARY` / `PLAIN_DICTIONARY`, general RLE bit widths `0..=32`, `read_dictionary`, dictionary-code option in `ReadOptions`, fixed 32-byte short-string dictionary slots) | Built, measured vs arrow-rs (up to 6.8x materialized, 79 GiB/s codes) |
| `src/kernel/` (1-bit & `0..=32`-bit RLE/bit-packed decoders, Arrow validity bitmap fills/shifted copies, `spread_values<const W: usize>`, PLAIN `BYTE_ARRAY` decode/skip/UTF-8 validation, power-of-two dictionary gather & short-string slots, narrow dictionary codes) | Built |
| Fuzz targets for the page header and column reads | Built (`page_header_arrow_diff`, `column_read_arrow_diff` in `fuzz/fuzz_targets/`, seeded by `examples/fuzz_corpus.rs`) |

## Who calls this, and with what

Three kinds of downstream user exist. Only the first is built now. The other two must be writable using nothing but the first one's public API (no `internals` feature), which is the test that the API is complete.

| User | What they want | What they call | When |
|---|---|---|---|
| Engine or runtime integrator | Full control of I/O, threads, and memory | The sans-I/O core: `open`, `Metadata::extract`, `ColumnReader` | This phase |
| Arrow or DataFusion user | `RecordBatch`es | The Arrow adapter, a thin wrapper that owns buffers and wraps them as arrays | Step 6 (a test-only version in this phase proves the handoff) |
| Application developer | "Read this file" | The reference scanner over local files | Step 4 |

The core's read flow for one column chunk, as the code stands:

```rust
// Once per file.
let Opened::File { metadata, schema } = open(tail, file_size, &limits, None)? else { /* fetch more */ };
metadata.extract(&request, &mut facts)?;

// Once per column, reused across chunks and files. Owns its scratch memory.
let mut reader = ColumnReader::new();
// Decompression state, shared by every column a caller reads one after another.
let mut codecs = Codecs::new();

// Once per column chunk.
let chunk = Chunk::new(schema.column(index)?, facts.location(slot)?)?;
let range = chunk.byte_range();          // the caller fetches these bytes however it likes
reader.begin(&chunk, &limits, ReadOptions::new());

// Until the chunk ends: decode up to `row_count` rows into the caller's buffers.
let mut output = ColumnOutput::new(&mut values);
let bytes = ChunkBytes::new(fetched, range.start);
let progress = reader.read(bytes, &mut codecs, &mut output, row_count)?;
```

**No threading in this phase.** The core starts no threads and holds no locks, atomics, or shared state; every call runs to completion on the thread that made it, and the tests and benchmarks of this phase are single-threaded. `ColumnReader` and `Codecs` are plain owned values, so nothing here has to change when a scanner later runs columns on several threads, but no part of that design is taken on now. (`Codecs` is what `docs/design.md` calls the worker context.)

Rules that hold for every call, taken from `docs/design.md`:

- **No I/O and no borrow that outlives a call.** `reader`, `codecs`, and `chunk` are plain values. The chunk's bytes are passed to every call; the reader keeps positions, never references.
- **A short input is a result, not an error.** If the bytes passed do not hold the next page, `read` reports the range it needs, as `open` does for a short tail. Callers that fetch a whole chunk never see it.
- **Nothing is allocated in steady state.** The reader's scratch grows only when a page or dictionary is larger than any before it.

## The column layout

The core writes Arrow's physical layout, defined by the Arrow columnar specification, with no Arrow dependency. Other engines use near-identical layouts, so this does not tie the core to Arrow; it is what makes the Arrow adapter free of copies.

| Buffer | Contents |
|---|---|
| Validity | One bit per row, least significant bit first, 1 = present. Parquet's bit-packed definition levels of maximum 1 use the same bit order. |
| Fixed-width values | Rows packed back to back, little-endian. A null row's value is unspecified. |
| String values | Every string's bytes back to back, plus `rows + 1` offsets as 32-bit little-endian integers. A null row repeats the previous offset. |
| Dictionary codes | One code per row in the narrowest of 8, 16, or 32 bits that holds the dictionary, plus the dictionary itself in the fixed-width or string layout above. |

- **32-bit string offsets only.** One batch holds at most 2 GiB of string bytes; a batch that would exceed it is cut short through the "output full" result. 64-bit offsets (Arrow's `LargeUtf8`) are deferred, not designed out: they would be a second offset width in the same layout.
- **Conversions only where the layouts differ.** `INT32`, `INT64`, `FLOAT`, `DOUBLE`, and their logical types (dates, timestamps, unsigned integers) are already in Arrow's layout. `BOOLEAN` (a bitmap in Arrow), `INT96`, decimals in fixed-length byte arrays, and float16 need conversion and come in Step 4.
- **Nested data extends the layout, not replaces it.** A list adds an offsets buffer and a struct adds a validity bitmap, both of which this layout already has. Nothing here blocks Step 7.

### Output buffers are byte slices (decided 2026-11-25)

Every output buffer is `&mut [u8]`, including fixed-width values, offsets, and codes.

- **Why:** This is the raw-bytes core taken literally. Kernels are written once per byte width over `[[u8; W]]` (through `as_chunks`), so `INT32`, `FLOAT`, and dates share one kernel with no `unsafe` and no trait. Reading PLAIN fixed-width values is a single copy. The output is well defined on every host. Arrow's own buffers are byte buffers, so the adapter passes them straight in.
- **Cost:** A caller holding a `Vec<i64>` must view it as bytes (for example with `bytemuck`) to pass it in. The Arrow adapter and the scanner hide this; a caller using the core directly does not get it for free.
- **Rejected:** typed slices (`&mut [i32]`, `&mut [f64]`, …) behind a sealed trait. Safe Rust cannot view `&mut [f32]` as `&mut [u32]`, so every kernel would be compiled once per type instead of once per width, and the public API would grow a type parameter.

### Buffer ownership

The core never owns its output: it writes into slices the caller provides. Whether the Arrow adapter pools buffers or allocates per batch is undecided and is settled at Step 6 with measurements. Either choice leaves the core's API unchanged.

## Public API

Private fields and `pub fn` accessors throughout, as in `metadata`. This is the whole designed surface; "Where this stands" says how much of it exists. What exists today: `Chunk` (including `definition_level_max`, `BYTE_ARRAY`, and `is_dictionary_encoded`), `ReadOptions` (with `verify_checksums`, `validate_utf8`, and `dictionary_codes`), `ColumnReader` with `begin`, `read`, `skip`, `read_dictionary`, `is_dictionary_codes`, `dictionary_code_size`, and `dictionary_value_count`, `Codecs`, `ChunkBytes`, `ColumnOutput` (values + optional offsets + optional validity + row count + null count + `values_size`), `Progress` (row count + null count + stopped reason including `Stopped::OutputFull { needed }`), and `Limits::page_size_max`.

One behaviour is settled by the code and not stated below: `read` fails with `ReadError::OutputTooSmall` (or `ReadError::OffsetsTooSmall` / `ReadError::ValidityTooSmall`), and reads nothing, when the fixed-sized output buffers cannot hold the rows already in them plus the rows asked for. It does not read fewer rows silently. For variable-width `BYTE_ARRAY` values, `output.values` may be smaller than the strings in `row_count`: `read` writes as many whole rows as fit and stops with `Stopped::OutputFull { needed }`, letting the caller either flush the batch or grow `output.values` and continue.

- **`Chunk`** — what the reader needs to know about one column chunk, copied out of the schema and footer: physical type, definition level maximum, codec, value count, byte range, and whether every data page is dictionary-encoded. Building it fails with `Unsupported` for a nested column (repetition level above 0) or a type outside this phase.
- **`ColumnReader`** — the decoding state and scratch for one column.
  - `begin(&chunk, &limits, options)` starts a chunk. `options` (`ReadOptions`) carries what the caller chooses explicitly: whether checksums are verified (default on), whether string bytes are validated as UTF-8, and the output form (values or dictionary codes).
  - `read(bytes, &mut codecs, &mut output, row_count) -> Result<Progress, ReadError>` decodes up to `row_count` rows, crossing page boundaries as needed.
  - `skip(bytes, row_count)` passes over rows without decoding them. It reads page headers and nothing else: no page body is fetched, checksummed, or decompressed, and the dictionary page is passed over. Rows skipped partway into a page are counted, and the page's decoders catch up when a later `read` prepares that page, so a page skipped through in pieces costs what a page skipped whole does. A page that is malformed past its header is reported by the `read` that needs it, not by `skip`. Every decoder supports passing over values from the start, because selection-aware reads (Step 5) depend on it. It takes no `Codecs`, since it never decompresses.
  - `read_dictionary(bytes, &mut codecs, &mut output)` decodes the dictionary page into the caller's buffers when the caller asked for codes.
- **`ChunkBytes<'a>`** — a slice of the file plus the file offset it starts at.
- **`ColumnOutput<'a>`** — the caller's buffers for one batch: values, optional offsets, optional validity, and the counts already written (`row_count`, `null_count`, `values_size`). Each call appends after those rows, so one batch can be filled from several pages, several calls, or several column chunks. A required column passes no validity buffer.
- **`Progress`** — rows written, how many were null, and why the call stopped: the rows asked for were written, the chunk ended, more input bytes are needed (with the range), or the values buffer is full (`Stopped::OutputFull { needed }`, reporting the bytes needed for the next string or remaining page).
- **`Codecs`** — the decompressors' reusable state.
- **`Limits`** gains `page_size_max`: the decompressed size of one page, checked before the reader's scratch is grown to hold it. A dictionary is a page, so it needs no limit of its own.
  - The Parquet format sets no limit on a page or its header. The only bound is the wire type: both page sizes are signed 32-bit integers. The default is therefore that maximum, which rejects nothing a well-formed file can hold; a caller reading untrusted files lowers it. If the limit proves to have no use it is removed.
  - A page header gets no limit. It is parsed in place and allocates nothing, and it cannot extend past the chunk's byte range, which was checked against the file.

Behaviours worth stating:

- **Validity is always written when a validity buffer is passed.** `Progress` reports the null count, so a caller can drop a bitmap that is all ones. Writing bits only after the first null saves at most one bit per row of output and complicates batches filled over several calls; revisit only on a measurement.
- **Variable-width `BYTE_ARRAY` stops cleanly on `Stopped::OutputFull`.** When `output.values` does not have room for the next string (or would push 32-bit offsets past `i32::MAX`), `read` stops before consuming that row, keeps all rows already decoded in `output` (rewinding nullable definition levels to the exact row), and returns `Stopped::OutputFull { needed }` with an upper bound for the remaining page bytes (at least the next string's length). When the remaining page's upper bound fits in `output.values` (`src.len() - 4 * valid_count <= dst_values.len()`), nullable decoding decodes dense values directly and spreads offsets in place using a branchless LUT.
- **Dictionary codes are offered per chunk, never per page.** Codes are available only when the footer's `encoding_stats` show every data page is dictionary-encoded; otherwise the caller gets values. If a chunk that claimed this turns out to hold a plain page, the read fails: an error, not wrong data. A caller that wants codes asks `Metadata::extract` for them with `Request::with_data_page_encodings` and reads `Location::data_page_encodings`.

## Module layout

| Path | Visibility | Contents |
|---|---|---|
| `src/page/` | `pub(crate)`, exposed through `internals` | Page framing. `wire/` holds the `PageHeader` decoder, built on `thrift/` the way `metadata/wire/` is. Also: finding the next page in a chunk's bytes, checksum verification, the codec interface, and `errors.rs`. |
| `src/kernel/` | `pub(crate)`, exposed through `internals` | Free functions over slices: bit-unpacking, the run-length/bit-packed hybrid, levels to validity, PLAIN fixed-width and `BYTE_ARRAY` decoding/skipping/UTF-8 validation, dictionary gather, and expanding dense values into rows. |
| `src/column/` | `pub` | `ColumnReader`, `Chunk`, `ReadOptions`, `ColumnOutput`, `Codecs`, and their errors. Holds all branching; kernels hold none. |

- `src/thrift/` stays protocol-only. The page header needs nothing new from it.
- `page/` and `column/` import the format's enums (`Encoding`, `CompressionCodec`, `PhysicalType`) from `metadata/`, where they stay. `Encoding::from_code` is `pub(crate)` so the page-header decoder can use it.

## Page framing

- **Header.** One Thrift struct with no length prefix in front of every page: page type, compressed and uncompressed sizes, an optional checksum, and a nested header for the page type. Its statistics are skipped. An index page is passed over. Unknown page types are passed over by their declared size.
- **Checks before use.** Sizes are non-negative, within `Limits`, and inside the chunk's range. A V2 page's level byte lengths fit inside the page. A page's value count does not exceed what the chunk has left.
- **Checksums.** CRC-32 of the page bytes as stored, verified by default when the header carries one.
- **V1 pages** are decompressed whole; the levels are length-prefixed inside. **V2 pages** store levels uncompressed in front of the values, so levels are read in place and only the values are decompressed, and only if `is_compressed` says so.
- **Decompression.** One internal slice-based call per codec, with the codec's context in `Codecs`. The result must be exactly the size the header declared. Uncompressed pages are decoded from the caller's bytes in place.
  - **Into the caller's buffer where the page is already the output.** A page of a required fixed-width PLAIN column decompresses to exactly the bytes the output wants. When a batch has room for the whole page, it is decompressed straight into the output and the copy out of scratch never happens. A page that does not fit what is left of the batch, or needs decoding after decompression (levels, dictionary indices, byte arrays), goes through the reader's scratch. Measured against sending every page through the scratch, this saves up to 2% on compressible pages and makes the read ~2.5 times faster on incompressible pages across Snappy, Zstd, and LZ4 raw, where decompression is itself close to a copy ([`column-read.md`](../perf/column-read.md)). The second case is why the path is kept. A page of the writers' default 20,000 rows fits only a batch larger than that, so the common batch of 8,192 rows always takes the scratch.
  - `zstd` (via `zstd_safe::DCtx`, allocated lazily on first Zstd page), `snap`, and `lzzzz` (`LZ4_decompress_safe`) all decompress in one call into an initialized `&mut [u8]`. The reader's scratch is a `Vec<u8>` kept at its high-water length so pages after the first neither reallocate nor zero-fill.
  - This phase: uncompressed, Snappy, Zstd, LZ4 raw, and LZ4 in the Hadoop framing (with raw-block fallback for legacy writers). Gzip and Brotli come in Step 4; LZO is unsupported.
- **Encryption** has one reserved place between framing and decompression. Nothing is built.

## Decoding

- **Scope.** `INT32`, `INT64`, `FLOAT`, `DOUBLE`, and `BYTE_ARRAY`, required or optional, flat. Encodings: `PLAIN`, `RLE_DICTIONARY`, the older `PLAIN_DICTIONARY`, and `RLE` levels. Everything else returns `Unsupported` naming the encoding or type.
- **Hybrid decoder.** Plain state: the current run (repeated value or bit-packed groups) and what is left of it. A repeated run is filled or skipped in one step. Bit-unpacking is one function per bit width, chosen once per run; the last partial group is copied to the stack first, so borrowed input never needs padding.
- **Definition levels (maximum 1).** A bit-packed group is already validity bits: it is copied with a shift and counted with a popcount. A repeated run is a fill. A page whose levels are one repeated run of 1 is known to have no nulls from its first run header. The footer's `null_count` is never used to skip levels.
- **PLAIN fixed-width.** A copy. For a nullable column, dense values are spread into their rows by the validity bits.
- **PLAIN byte arrays.** Decoded into Arrow 32-bit offsets and contiguous string bytes (`src/kernel/byte_array.rs`), using 32-byte fixed-block copies for short strings, an 8-wide constant-length guess-and-verify fast path, a branchless 1 KiB LUT for nullable offset spreading, and ASCII-fast-pathed `simdutf8` + continuation-byte boundary validation; see "Short strings" below for the measured verdicts.
- **Dictionaries.** A dictionary page is a PLAIN page of required values and uses the same decoder. When values are wanted, it is decoded into reader-owned storage rounded up to a power of two, so `index & (capacity - 1)` is in range by construction and safe Rust drops the bounds check. Indices are still validated: not at all when the bit width alone proves them in range, otherwise once per block by their maximum.
- **One path per step.** `read` has one page loop for every value kind and encoding (`ColumnReader::read_pages`), a page has one way of becoming ready (`PendingPage::prepare`), and levels become validity bits in one place (`decode_levels` in `src/column/page.rs`). What differs between fixed-width values, dictionary codes, and byte arrays is one `match` per decode step. In dictionary-codes mode `read_dictionary` reads the dictionary page out as the required PLAIN page it is, through the same `ActivePage`, so it streams, resumes, and decompresses straight into the output by the same code as a data page. A nullable batch of byte arrays, PLAIN or dictionary, decodes its dense values first and then spreads their offsets over the null rows; when the values buffer fills, the same spread stops at the row that did not fit.
- **Scalar code only.** Kernels are written as clean fixed-block loops and checked with `cargo xtask asm`. Explicit SIMD waits for a profile that asks for it.

## Short strings

A PLAIN page of byte arrays is a chain: each value's position is known only after the length before it has been read. Walked one value at a time, that costs a load and an add per value however the loop is written, which bounds short strings far below copy speed. Each design below was measured against the plain walk on the 64 MiB corpus (full results in [`docs/perf/column-read.md`](../perf/column-read.md)):

1. **Guess the offsets, then verify them.**
   - **Constant length (KEPT).** When the first three values share a length in `1..=32`, verify 8 length prefixes in parallel (`XOR | OR`) and copy 8 blocks (`decode_const_len_blocks::<16>` / `::<32>`), falling back on any mismatch. Cut `byte_array_const/read` by **-61.1%** on top of fixed-block copy (8.215 ms -> **3.182 ms**, **19.64 GiB/s**, **19.8x vs `arrow-rs`**) with zero regression on variable-length strings.
   - **Scanning for `[len, 0, 0, 0]` prefixes (REJECTED).** A 64-byte SWAR zero-byte scan + parallel boundary proof + 32-byte copy regressed `byte_array_short/read` by **+222.3%** (9.660 ms -> 31.122 ms) and `byte_array_utf8/read` by **+307.5%** (6.176 ms -> 25.167 ms). Once fixed-block copy eliminates `memmove`, the plain walk already sits at ~5.8 cycles/string (L1D load-to-use floor), far below the ~18–24 cycles/string cost of scalar SWAR masking and serial bit extraction.
2. **Copy without a branch per value (KEPT).** Copying a fixed 32-byte block (`[u8; 32]`) for `len <= 32` when 32 bytes remain in `src` and `dst_values` (falling back to exact `copy_from_slice` on the final tail) eliminated the 88% `memmove` bottleneck: **-80.7%** on `byte_array_short/read` (50.053 ms -> **9.660 ms**, 6.47 GiB/s), **-81.1%** on `byte_array_utf8/read` (32.729 ms -> **6.164 ms**, 10.14 GiB/s), and **-42.7%** on `byte_array_const/read`.
3. **Dictionary entries in fixed slots (KEPT).** When every entry in a `BYTE_ARRAY` dictionary is `<= 32` bytes (and `entry_count <= 65_536`), `DictionaryBuffer` stores power-of-two `short_slots: Vec<[u8; 32]>` + `short_lens: Vec<u8>`. Materializing a row loads and stores a 32-byte slot directly with zero `[start, len]` indirection. Measured in full 6-round paired run `dict-h3-read` (0.0% `scan` control drift, `p <= 0.05`): cut `byte_array_dict_short/read` by **-28.6%** (8.177 ms -> **5.831 ms**, **10.72 GiB/s**, **6.5x vs `arrow-rs`**) and `byte_array_dict_nullable_half/read` by **-19.4%** (12.160 ms -> **9.806 ms**, **6.37 GiB/s**, **4.0x vs `arrow-rs`**).
4. **Decompress into the output and compact in place (REJECTED).** Measured in a full 6-round paired run (`ba-h4`) on `byte_array_short_lz4_raw/read_wide`: 30.393 ms vs 30.320 ms (+0.2% `~`, 0 faster / 0 slower). Unlike fixed-width columns (where direct decompression eliminates the decode pass altogether), `BYTE_ARRAY` still has to read every length prefix and shift every string byte, and the reused `scratch` buffer (~280 KiB/page) is already L2-resident.
5. **Not doing the work.** Dictionary codes skip materialization altogether (measured at **78.84 GiB/s** on `byte_array_dict_short/read_codes`, **7.4x faster** than materialized and **48x faster** than `arrow-rs` materialized), and the `DELTA_LENGTH_BYTE_ARRAY` encoding (Step 4) stores lengths apart from bytes, so a page is one copy and one running sum. Parkay's writer should prefer it for strings it does not dictionary-encode; for files Parkay writes, the chain does not exist.

Views into page bytes would avoid the copy too, and stay deferred as decided.

## Tests and oracles

- **Integration tests** are in `tests/integration/`: fixtures written by arrow-rs, compared value for value with what was written and with arrow-rs's reader. Reading every supported column of parquet-testing is added once enough of the format is read for those files to have supported columns.
- **Generated streams.** Test-only generators pick a random list of runs and serialize it, producing legal streams arrow-rs never writes (runs of length 1, padded final groups, every bit width). These are not encoders and make no encoding choices. Real encode kernels are built with the writer and get their own benchmarking and profiling.
- **Fuzzing.** New targets for the page header and for column reads compared with arrow-rs.
- **Benchmarks** (`benches/column.rs`, fixtures in `bench-support/src/columns.rs`) touch every output byte, report decoded bytes per second, and compare against arrow-rs and the floors in the cost sketch. A fixture is added with each piece of the reader.

## Decided (2026-11-25, updated 2026-11-28)

- Output buffers are byte slices.
- Dependencies: `crc32fast`, `zstd`, `snap`, `lzzzz`, and `simdutf8`; as dev-dependencies, `arrow-array` with `arrow-buffer` (for the test that wraps the core's output as Arrow arrays).
- Crate-wide `deny(unsafe_code)` stays, and encoded blocks stay internal.
- The older `PLAIN_DICTIONARY` encoding is in scope.
- No threading in this phase.
- `Request::with_data_page_encodings` stays a request of its own ([`docs/perf/data-page-encodings.md`](../perf/data-page-encodings.md)).
- The cost of finding a page, about 40 ns, is left as it is until a profile of a realistic file shows it ([`docs/perf/column-read.md`](../perf/column-read.md)).
- Short-string PLAIN decoding keeps 32-byte fixed-block copies (H2) and 8-wide constant-length guess-and-verify (H1a), short-string dictionaries keep fixed 32-byte slots (H3), and SWAR zero-byte prefix scanning (H1b) and direct-to-output in-place compaction (H4) are rejected based on paired benchmarks ([`docs/perf/column-read.md`](../perf/column-read.md)).
