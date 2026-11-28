# Column reads (`src/page/`, `src/kernel/`, `src/column/`)

> **Status: in progress (2026-11-27).** This is the design note for Step 2 of the order of work in `docs/design.md`. Part of it is built and the rest is design; "Where this stands" below says which is which, and the sections after it describe the whole design. The cost sketch and the measurements are in [`docs/perf/column-read.md`](../perf/column-read.md).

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
| Byte arrays | Not built |
| Dictionaries and dictionary codes | Not built |
| `read_dictionary`, UTF-8 and dictionary-code options in `ReadOptions`, offsets in `ColumnOutput` | Not built |
| Padding a chunk's range for old writers | Not built |
| `src/kernel/` (1-bit RLE/bit-packed decoder, Arrow validity bitmap fills/shifted copies, `spread_values<const W: usize>`) | Built |
| Fuzz targets for the page header and column reads | Not built |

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

The design adds the file's writer quirks to `Chunk::new`, and further choices (UTF-8 validation, dictionary codes) to `ReadOptions`, as the pieces that need them are built.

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

Private fields and `pub fn` accessors throughout, as in `metadata`. This is the whole designed surface; "Where this stands" says how much of it exists. What exists today: `Chunk` (including `definition_level_max`), `ReadOptions` (with `verify_checksums`), `ColumnReader` with `begin`, `read`, and `skip`, `Codecs`, `ChunkBytes`, `ColumnOutput` (values + optional validity + row count + null count), `Progress` (row count + null count + stopped reason), and `Limits::page_size_max`.

One behaviour is settled by the code and not stated below: `read` fails with `ReadError::OutputTooSmall`, and reads nothing, when the output cannot hold the rows already in it plus the rows asked for. It does not read fewer rows silently.

- **`Chunk`** — what the reader needs to know about one column chunk, copied out of the schema and footer: physical type, definition level maximum, codec, value count, byte range, whether every data page is dictionary-encoded, and the writer quirks below. Building it fails with `Unsupported` for a nested column (repetition level above 0) or a type outside this phase.
- **`ColumnReader`** — the decoding state and scratch for one column.
  - `begin(&chunk, &limits, options)` starts a chunk. `options` (`ReadOptions`) carries what the caller chooses explicitly: whether checksums are verified (default on), whether string bytes are validated as UTF-8, and the output form (values or dictionary codes).
  - `read(bytes, &mut codecs, &mut output, row_count) -> Result<Progress, ReadError>` decodes up to `row_count` rows, crossing page boundaries as needed.
  - `skip(bytes, &mut codecs, row_count)` passes over rows without decoding them, and without decompressing a page that is skipped whole. Every decoder supports skipping from the start, because selection-aware reads (Step 5) depend on it.
  - `read_dictionary(bytes, &mut codecs, &mut output)` decodes the dictionary page into the caller's buffers when the caller asked for codes.
- **`ChunkBytes<'a>`** — a slice of the file plus the file offset it starts at.
- **`ColumnOutput<'a>`** — the caller's buffers for one batch: values, optional offsets, optional validity, and the number of rows already written. Each call appends after those rows, so one batch can be filled from several pages, several calls, or several column chunks. A required column passes no validity buffer.
- **`Progress`** — rows written, how many were null, and why the call stopped: the rows asked for were written, the chunk ended, more input bytes are needed (with the range), or the values buffer is full (with the size the current page needs).
- **`Codecs`** — the decompressors' reusable state.
- **`Limits`** gains `page_size_max`: the decompressed size of one page, checked before the reader's scratch is grown to hold it. A dictionary is a page, so it needs no limit of its own.
  - The Parquet format sets no limit on a page or its header. The only bound is the wire type: both page sizes are signed 32-bit integers. The default is therefore that maximum, which rejects nothing a well-formed file can hold; a caller reading untrusted files lowers it. If the limit proves to have no use it is removed.
  - A page header gets no limit. It is parsed in place and allocates nothing, and it cannot extend past the chunk's byte range, which was checked against the file.

Behaviours worth stating:

- **Validity is always written when a validity buffer is passed.** `Progress` reports the null count, so a caller can drop a bitmap that is all ones. Writing bits only after the first null saves at most one bit per row of output and complicates batches filled over several calls; revisit only on a measurement.
- **String output is sized before it is written, without a pass.** A PLAIN page of byte arrays holds a 4-byte length in front of each value and nothing else, so its string bytes total the size of its values section minus four times its count of non-null values. Both are known before any value is read. A values buffer that is too small is reported before anything is written, never partway through a page.
- **Dictionary codes are offered per chunk, never per page.** Codes are available only when the footer's `encoding_stats` show every data page is dictionary-encoded; otherwise the caller gets values. If a chunk that claimed this turns out to hold a plain page, the read fails: an error, not wrong data. A caller that wants codes asks `Metadata::extract` for them with `Request::with_data_page_encodings` and reads `Location::data_page_encodings`.

## Module layout

| Path | Visibility | Contents |
|---|---|---|
| `src/page/` | `pub(crate)` | Page framing. `wire/` holds the `PageHeader` decoder, built on `thrift/` the way `metadata/wire/` is. Also: finding the next page in a chunk's bytes, checksum verification, the codec interface, and `errors.rs`. |
| `src/kernel/` | `pub(crate)`, exposed through `internals` | Free functions over slices: bit-unpacking, the run-length/bit-packed hybrid, levels to validity, PLAIN decoding, dictionary gather, and expanding dense values into rows. |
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
- **Writer quirks**, identified once per file from `created_by`: parquet-mr before PARQUET-816 under-reported chunk length, so the chunk's range is padded by up to 100 bytes, never past the end of the file.
- **Encryption** has one reserved place between framing and decompression. Nothing is built.

## Decoding

- **Scope.** `INT32`, `INT64`, `FLOAT`, `DOUBLE`, and `BYTE_ARRAY`, required or optional, flat. Encodings: `PLAIN`, `RLE_DICTIONARY`, the older `PLAIN_DICTIONARY`, and `RLE` levels. Everything else returns `Unsupported` naming the encoding or type.
- **Hybrid decoder.** Plain state: the current run (repeated value or bit-packed groups) and what is left of it. A repeated run is filled or skipped in one step. Bit-unpacking is one function per bit width, chosen once per run; the last partial group is copied to the stack first, so borrowed input never needs padding.
- **Definition levels (maximum 1).** A bit-packed group is already validity bits: it is copied with a shift and counted with a popcount. A repeated run is a fill. A page whose levels are one repeated run of 1 is known to have no nulls from its first run header. The footer's `null_count` is never used to skip levels.
- **PLAIN fixed-width.** A copy. For a nullable column, dense values are spread into their rows by the validity bits.
- **PLAIN byte arrays.** Offsets are written and the bytes copied with their length prefixes removed. How this is done is the open design question of the phase; see "Short strings" below.
- **Dictionaries.** A dictionary page is a PLAIN page of required values and uses the same decoder. When values are wanted, it is decoded into reader-owned storage rounded up to a power of two, so `index & (capacity - 1)` is in range by construction and safe Rust drops the bounds check. Indices are still validated: not at all when the bit width alone proves them in range, otherwise once per block by their maximum.
- **Scalar code only.** Kernels are written as clean fixed-block loops and checked with `cargo xtask asm`. Explicit SIMD waits for a profile that asks for it.

## Short strings

A PLAIN page of byte arrays is a chain: each value's position is known only after the length before it has been read. Walked one value at a time, that costs a load and an add per value however the loop is written, which bounds short strings far below copy speed. These are the designs that go around the chain instead of through it. Each is a hypothesis; none is adopted until it is measured against the plain walk on real columns.

1. **Guess the offsets, then verify them.** A set of guessed value positions is the true parse exactly when the first is at the start of the page, each one satisfies `next = position + 4 + length(position)`, and the last ends at the end of the page. Every one of those checks is independent of the others, so the processor runs them side by side with no chain. The walk is replaced by a guess that is cheap and a proof that is parallel, which is what chunk templates did to the Thrift walk in the footer. Sources of guesses:
   - **Constant length.** Identifiers, dates, codes, and hashes are the same length throughout. Guess that every value is as long as the first; the positions are then an arithmetic sequence.
   - **Scanning for the prefixes.** A length below 256 is one byte followed by three zero bytes, and valid UTF-8 text holds no zero bytes unless it holds NUL characters. A data-parallel scan for runs of three zeros therefore finds the length prefixes of a page of short strings at scan speed. Empty strings and embedded NULs produce guesses that fail the proof for their span, and that span falls back to the walk.
   - A failed proof costs the time of the guess and nothing else: the walk then runs as it would have.
2. **Copy without a branch per value.** Once positions are known, moving a short string with a copy sized to its length costs a mispredicted branch or a call per value. Copying a fixed block that covers the longest short string and advancing by the true length does not. The output cursor then advances by an add per value, and the offsets are a running sum of the lengths. This needs a few bytes of slack at the end of the output, which is reader-side detail handled at the last values of a page, not a requirement on the caller's input.
3. **Dictionary entries in fixed slots.** When a dictionary's strings are short, store each entry in a fixed-size slot beside its length. Materializing a row is then a fixed-size load at an index the page already gives, with no chain on the input at all. Most short strings in real files are dictionary-encoded, so this is the common case, not the plain page.
4. **Decompress into the output and compact in place.** For a compressed page the string bytes can be decompressed straight into the caller's values buffer and the length prefixes squeezed out by moving each value left, which never overwrites bytes not yet read. The page is then written once and read once in the same cache lines, with no separate scratch.
5. **Not doing the work.** Dictionary codes skip materialization altogether, and the `DELTA_LENGTH_BYTE_ARRAY` encoding (Step 4) stores lengths apart from bytes, so a page is one copy and one running sum. Parkay's writer should prefer it for strings it does not dictionary-encode; for files Parkay writes, the chain does not exist.

Views into page bytes would avoid the copy too, and stay deferred as decided.

## Tests and oracles

- **Integration tests** are in `tests/integration/`: fixtures written by arrow-rs, compared value for value with what was written and with arrow-rs's reader. Reading every supported column of parquet-testing is added once enough of the format is read for those files to have supported columns.
- **Generated streams.** Test-only generators pick a random list of runs and serialize it, producing legal streams arrow-rs never writes (runs of length 1, padded final groups, every bit width). These are not encoders and make no encoding choices. Real encode kernels are built with the writer and get their own benchmarking and profiling.
- **Fuzzing.** New targets for the page header and for column reads compared with arrow-rs.
- **Benchmarks** (`benches/column.rs`, fixtures in `bench-support/src/columns.rs`) touch every output byte, report decoded bytes per second, and compare against arrow-rs and the floors in the cost sketch. A fixture is added with each piece of the reader.

## Decided (2026-11-25, updated 2026-11-27)

- Output buffers are byte slices.
- Dependencies: `crc32fast`, `zstd`, `snap`, `lzzzz`, and `simdutf8`; as dev-dependencies, `arrow-array` with `arrow-buffer` (for the test that wraps the core's output as Arrow arrays).
- Crate-wide `deny(unsafe_code)` stays, and encoded blocks stay internal.
- The older `PLAIN_DICTIONARY` encoding is in scope.
- No threading in this phase.
- `Request::with_data_page_encodings` stays a request of its own ([`docs/perf/data-page-encodings.md`](../perf/data-page-encodings.md)).
- The cost of finding a page, about 40 ns, is left as it is until a profile of a realistic file shows it ([`docs/perf/column-read.md`](../perf/column-read.md)).
