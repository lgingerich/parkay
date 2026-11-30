# Column reads (`src/page/`, `src/kernel/`, `src/column/`)

> **Status: Steps 2 and 3a complete (2026-11-28, 2026-11-30).** Step 2 (page framing and the first column slice) and Step 3a (the remaining physical types) of the order of work in `docs/design.md` are built, benchmarked, and differentially fuzzed against `arrow-rs`. The cost sketches and all measurements are in [`docs/perf/column-read.md`](../perf/column-read.md). The encodings of Steps 3b–3d are next.

What this phase adds: given the bytes of one column chunk, the core splits them into pages, verifies and decompresses them, and decodes flat columns of every physical type into buffers the caller owns. The one canonical read path is the point of the phase; the public API below is the thinnest surface that exposes it.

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
| The value model (Step 3a): a run-time value width (`ValueWidth`, never 0), and a chunk's stored form and output form (`ValueForm`, with any `Conversion` between them) chosen once in `Chunk::new`; `Chunk::values_layout` (`ValuesLayout::{Fixed, Bitmap, Variable}`) in place of `value_size` | Built |
| `FIXED_LEN_BYTE_ARRAY` of any `type_length` above 0, read as stored (required & nullable, PLAIN & dictionary, V1 & V2, all codecs, skipping) | Built, at the copy floor for required PLAIN |
| PLAIN `BOOLEAN` into an Arrow bitmap (required & nullable, V1 & V2, all codecs, skipping, appended at any bit) | Built, measured vs arrow-rs |
| `INT96` converted to 8-byte nanoseconds since the Unix epoch (PLAIN & dictionary) | Built, measured vs arrow-rs |
| Decimals in `FIXED_LEN_BYTE_ARRAY` and `BYTE_ARRAY` converted to 16- or 32-byte little-endian integers (PLAIN & dictionary) | Built, measured vs arrow-rs |
| `src/kernel/` (1-bit & `0..=32`-bit RLE/bit-packed decoders, Arrow bitmap fills and shifted bit copies for validity and `BOOLEAN` values, `spread_values<const W: usize>` and `spread_values_width` for any width, `spread_bits` for one-bit values, PLAIN `BYTE_ARRAY` decode/skip/UTF-8 validation, power-of-two dictionary gather at a constant or run-time width & short-string slots, narrow dictionary codes, and the `INT96` and decimal conversions in `convert.rs`) | Built |
| Fuzz targets for the page header and column reads | Built (`page_header_arrow_diff`, `column_read_arrow_diff` in `fuzz/fuzz_targets/`, seeded by `examples/fuzz_corpus.rs`); column reads of every physical type are compared with arrow-rs, converted types against arrow-rs's own conversion |

## Who calls this, and with what

Three kinds of downstream user exist. Only the first is built now. The other two must be writable using nothing but the first one's public API (no `internals` feature), which is the test that the API is complete.

| User | What they want | What they call | When |
|---|---|---|---|
| Engine or runtime integrator | Full control of I/O, threads, and memory | The sans-I/O core: `open`, `Metadata::extract`, `ColumnReader` | This phase |
| Arrow or DataFusion user | `RecordBatch`es | The Arrow adapter, a thin wrapper that owns buffers and wraps them as arrays | Step 6 (a test-only version in this phase proves the handoff) |
| Application developer | "Read this file" | The reference scanner over local files | Step 7b |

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
| Fixed-width values | Rows packed back to back, little-endian. A null row's bytes are unspecified. `FIXED_LEN_BYTE_ARRAY` read as stored is fixed-size binary: `type_length` bytes a row, in the order stored. |
| Bitmap values (`BOOLEAN`) | One bit per row, in the validity layout: `row_count.div_ceil(8)` bytes. A null row's bit is unspecified. |
| String values | Every string's bytes back to back, plus `rows + 1` offsets as 32-bit little-endian integers. A null row repeats the previous offset. |
| Dictionary codes | One code per row in the narrowest of 8, 16, or 32 bits that holds the dictionary, plus the dictionary itself in the fixed-width or string layout above (converted, for the types that convert). |

- **32-bit string offsets only.** One batch holds at most 2 GiB of string bytes; a batch that would exceed it is cut short through the "output full" result. 64-bit offsets (Arrow's `LargeUtf8`) are deferred, not designed out: they would be a second offset width in the same layout.
- **Conversions only where the layouts differ.** `INT32`, `INT64`, `FLOAT`, `DOUBLE`, and their logical types (dates, timestamps, unsigned integers, and decimals in `INT32` or `INT64`, Arrow's `Decimal32` and `Decimal64`) are already in Arrow's layout, as is `FIXED_LEN_BYTE_ARRAY` read as stored (`FixedSizeBinary`; UUIDs and intervals, and float16, whose 2 bytes are already little-endian and need no conversion). PLAIN `BOOLEAN` is already a bitmap in Arrow's bit order, so it is a shifted bit copy, not a conversion. Two kinds of value are converted: `INT96` to 8-byte signed nanoseconds since the Unix epoch (`Timestamp(Nanosecond)`), and decimals in `FIXED_LEN_BYTE_ARRAY` and `BYTE_ARRAY` (big-endian two's complement) to 16- or 32-byte little-endian integers (`Decimal128`, `Decimal256`): PLAIN values as they are decoded, and a dictionary once as it is loaded.
- **Nested data extends the layout, not replaces it.** A list adds an offsets buffer and a struct adds a validity bitmap, both of which this layout already has. Nothing here blocks Step 4.

### Output buffers are byte slices (decided 2026-11-25)

Every output buffer is `&mut [u8]`, including fixed-width values, bitmaps, offsets, and codes.

- **Why:** This is the raw-bytes core taken literally. Kernels are written once per byte width over `[[u8; W]]` (through `as_chunks`), or once for a width known only at run time, so `INT32`, `FLOAT`, and dates share one kernel with no `unsafe` and no trait, and a `FIXED_LEN_BYTE_ARRAY` of any width needs no new code. Reading PLAIN fixed-width values is a single copy. The output is well defined on every host. Arrow's own buffers are byte buffers, so the adapter passes them straight in.
- **Cost:** A caller holding a `Vec<i64>` must view it as bytes (for example with `bytemuck`) to pass it in. The Arrow adapter and the scanner hide this; a caller using the core directly does not get it for free.
- **Rejected:** typed slices (`&mut [i32]`, `&mut [f64]`, …) behind a sealed trait. Safe Rust cannot view `&mut [f32]` as `&mut [u32]`, so every kernel would be compiled once per type instead of once per width, and the public API would grow a type parameter.

### Buffer ownership

The core never owns its output: it writes into slices the caller provides. Whether the Arrow adapter pools buffers or allocates per batch is undecided and is settled at Step 6 with measurements. Either choice leaves the core's API unchanged.

## Public API

Private fields and `pub fn` accessors throughout, as in `metadata`. All of it is built. `ColumnReader` also has `is_dictionary_codes`, `dictionary_code_size`, and `dictionary_value_count` for a caller reading codes.

One behaviour is settled by the code and not stated below: `read` fails with `ReadError::OutputTooSmall` (or `ReadError::OffsetsTooSmall` / `ReadError::ValidityTooSmall`), and reads nothing, when the fixed-sized output buffers (fixed-width values, bitmaps, offsets, validity) cannot hold the rows already in them plus the rows asked for. It does not read fewer rows silently. For variable-width `BYTE_ARRAY` values, `output.values` may be smaller than the strings in `row_count`: `read` writes as many whole rows as fit and stops with `Stopped::OutputFull { needed }`, letting the caller either flush the batch or grow `output.values` and continue.

- **`Chunk`** — what the reader needs to know about one column chunk, copied out of the schema and footer: physical type, definition level maximum, codec, value count, byte range, whether every data page is dictionary-encoded, and how its values are stored and written (chosen once here, from the physical and logical type). Building it fails with `ChunkError::Unsupported` for a nested column (`Unsupported::Nested`), a `FIXED_LEN_BYTE_ARRAY` with `type_length` 0 (`Unsupported::PhysicalType`), or a decimal no Arrow decimal holds or stored wider than its integer (`Unsupported::LogicalType`); see "Decided".
  - `values_layout()` returns `ValuesLayout`, which says how a read lays out the rows in `output.values`: `Fixed { value_size }` (bytes a row, after any conversion), `Bitmap` (`BOOLEAN`), or `Variable` (`BYTE_ARRAY` other than decimals, with offsets). Callers size their buffers by it. It replaced `value_size`, which could not describe a bitmap. When reading dictionary codes, it is the layout of the dictionary that `read_dictionary` writes.
- **`ColumnReader`** — the decoding state and scratch for one column.
  - `begin(&chunk, &limits, options)` starts a chunk. `options` (`ReadOptions`) carries what the caller chooses explicitly: whether checksums are verified (default on), whether string bytes are validated as UTF-8, and the output form (values or dictionary codes).
  - `read(bytes, &mut codecs, &mut output, row_count) -> Result<Progress, ReadError>` decodes up to `row_count` rows, crossing page boundaries as needed.
  - `skip(bytes, row_count)` passes over rows without decoding them. It reads page headers and nothing else: no page body is fetched, checksummed, or decompressed, and the dictionary page is passed over. Rows skipped partway into a page are counted, and the page's decoders catch up when a later `read` prepares that page, so a page skipped through in pieces costs what a page skipped whole does. A page that is malformed past its header is reported by the `read` that needs it, not by `skip`. Every decoder supports passing over values from the start, because selection-aware reads (Step 5b) depend on it. It takes no `Codecs`, since it never decompresses.
  - `read_dictionary(bytes, &mut codecs, &mut output)` decodes the dictionary page into the caller's buffers when the caller asked for codes, in the chunk's `values_layout`: `INT96` and decimal entries converted, as rows are, so codes index the values a materialized read would write.
- **`ChunkBytes<'a>`** — a slice of the file plus the file offset it starts at.
- **`ColumnOutput<'a>`** — the caller's buffers for one batch: values, optional offsets, optional validity, and the counts already written (`row_count`, `null_count`, `values_size`). Each call appends after those rows, so one batch can be filled from several pages, several calls, or several column chunks; a bitmap is appended at whatever bit the last call ended, keeping the bits before it. `values_size` is the bytes holding the rows so far, which for a bitmap is `row_count.div_ceil(8)` however many calls wrote them. A required column passes no validity buffer.
- **`Progress`** — rows written, how many were null, and why the call stopped: the rows asked for were written, the chunk ended, more input bytes are needed (with the range), or the values buffer is full (`Stopped::OutputFull { needed }`, reporting the bytes needed for the next string or remaining page).
- **`Codecs`** — the decompressors' reusable state.
- **`Limits`** gains `page_size_max`: the decompressed size of one page, checked before the reader's scratch is grown to hold it. A dictionary is a page, so it needs no limit of its own.
  - The Parquet format sets no limit on a page or its header. The only bound is the wire type: both page sizes are signed 32-bit integers. The default is therefore that maximum, which rejects nothing a well-formed file can hold; a caller reading untrusted files lowers it. If the limit proves to have no use it is removed.
  - A page header gets no limit. It is parsed in place and allocates nothing, and it cannot extend past the chunk's byte range, which was checked against the file.

Behaviours worth stating:

- **Validity is always written when a validity buffer is passed.** `Progress` reports the null count, so a caller can drop a bitmap that is all ones. Writing bits only after the first null saves at most one bit per row of output and complicates batches filled over several calls; revisit only on a measurement.
- **Variable-width `BYTE_ARRAY` stops cleanly on `Stopped::OutputFull`.** When `output.values` does not have room for the next string (or would push 32-bit offsets past `i32::MAX`), `read` stops before consuming that row, keeps all rows already decoded in `output` (rewinding nullable definition levels to the exact row), and returns `Stopped::OutputFull { needed }` with an upper bound for the remaining page bytes (at least the next string's length).
- **Dictionary codes are offered per chunk, never per page.** Codes are available only when the footer's `encoding_stats` show every data page is dictionary-encoded; otherwise the caller gets values. If a chunk that claimed this turns out to hold a plain page, the read fails: an error, not wrong data. A caller that wants codes asks `Metadata::extract` for them with `Request::with_data_page_encodings` and reads `Location::data_page_encodings`. A `BOOLEAN` chunk never reads as codes: the format gives it no dictionary, so a footer claiming one is not believed, and a dictionary page in it is an error (`PageError::UnexpectedDictionary`).
- **Errors added by Step 3a.** `Unsupported::LogicalType` (from `Chunk::new`, above) and `ReadError::DecimalTooWide { offset, value_size, value_size_max }`, for a `BYTE_ARRAY` decimal longer than its integer, from a data page or from `read_dictionary`. `RLE`-encoded booleans are `ReadError::Unsupported` with `Unsupported::Encoding(Rle)` until Step 3b.

## Module layout

| Path | Visibility | Contents |
|---|---|---|
| `src/page/` | `pub(crate)`, exposed through `internals` | Page framing. `wire/` holds the `PageHeader` decoder, built on `thrift/` the way `metadata/wire/` is. Also: finding the next page in a chunk's bytes, checksum verification, the codec interface, and `errors.rs`. |
| `src/kernel/` | `pub(crate)`, exposed through `internals` | Free functions over slices: bit-unpacking, the run-length/bit-packed hybrid, levels to validity, bitmap copies, PLAIN fixed-width and `BYTE_ARRAY` decoding/skipping/UTF-8 validation, dictionary gather, expanding dense values (or bits) into rows, and value conversions. |
| `src/column/` | `pub` | `ColumnReader`, `Chunk`, `ValuesLayout`, `ReadOptions`, `ColumnOutput`, `Codecs`, and their errors. Holds all branching; kernels hold none. `conversion.rs` decodes PLAIN values that convert. |

- `src/thrift/` stays protocol-only. The page header needs nothing new from it.
- `page/` and `column/` import the format's enums (`Encoding`, `CompressionCodec`, `PhysicalType`) from `metadata/`, where they stay. `Encoding::from_code` is `pub(crate)` so the page-header decoder can use it.

## Page framing

- **Header.** One Thrift struct with no length prefix in front of every page: page type, compressed and uncompressed sizes, an optional checksum, and a nested header for the page type. Its statistics are skipped. An index page is passed over. Unknown page types are passed over by their declared size.
- **Checks before use.** Sizes are non-negative, within `Limits`, and inside the chunk's range. A V2 page's level byte lengths fit inside the page. A page's value count does not exceed what the chunk has left.
- **Checksums.** CRC-32 of the page bytes as stored, verified by default when the header carries one.
- **V1 pages** are decompressed whole; the levels are length-prefixed inside. **V2 pages** store levels uncompressed in front of the values, so levels are read in place and only the values are decompressed, and only if `is_compressed` says so.
- **Decompression.** One internal slice-based call per codec, with the codec's context in `Codecs`. The result must be exactly the size the header declared. Uncompressed pages are decoded from the caller's bytes in place.
  - **Into the caller's buffer where the page is already the output.** A page of a required fixed-width PLAIN column that is not converted decompresses to exactly the bytes the output wants. When a batch has room for the whole page, it is decompressed straight into the output and the copy out of scratch never happens. A page that does not fit what is left of the batch, or needs decoding after decompression (levels, dictionary indices, byte arrays), goes through the reader's scratch. Measured against sending every page through the scratch, this saves up to 2% on compressible pages and makes the read ~2.5 times faster on incompressible pages across Snappy, Zstd, and LZ4 raw, where decompression is itself close to a copy ([`column-read.md`](../perf/column-read.md)). The second case is why the path is kept. A page of the writers' default 20,000 rows fits only a batch larger than that, so the common batch of 8,192 rows always takes the scratch.
  - `zstd` (via `zstd_safe::DCtx`, allocated lazily on first Zstd page), `snap`, and `lzzzz` (`LZ4_decompress_safe`) all decompress in one call into an initialized `&mut [u8]`. The reader's scratch is a `Vec<u8>` kept at its high-water length so pages after the first neither reallocate nor zero-fill.
  - Gzip goes through `libdeflater` (C libdeflate), one reused decompressor. A page is nearly always one gzip member, read in one call. Several members back to back are one valid gzip file and are read too: `libdeflater` does not report how many bytes a member took, so the next member is found by searching for the trailer (CRC-32 and size) of the one just decompressed. The optional header checksum is not verified; the data checksum is.
  - Brotli goes through the pure-Rust `brotli-decompressor`. The decoder asks an allocator for its ring buffer and tables on every stream, so `Codecs` hands it the buffers of earlier pages and takes them back, and steady-state reads allocate nothing. `Codecs` keeps what the largest page needed (at most the 16 MiB window plus tables).
  - Neither format states its decompressed size up front, so a Gzip or Brotli page larger than its header declares is reported as malformed, not as a size mismatch.
  - Read: uncompressed, Snappy, Gzip, Brotli, Zstd, LZ4 raw, and LZ4 in the Hadoop framing (with raw-block fallback for legacy writers). LZO is unsupported.
- **Encryption** has one reserved place between framing and decompression. Nothing is built.

## Decoding

- **Scope.** `BOOLEAN`, `INT32`, `INT64`, `INT96` (as nanoseconds), `FLOAT`, `DOUBLE`, `FIXED_LEN_BYTE_ARRAY` (as stored, or decimals converted), and `BYTE_ARRAY` (as bytes and offsets, or decimals converted), required or optional, flat. Encodings: `PLAIN`, `RLE_DICTIONARY`, the older `PLAIN_DICTIONARY` (every type but `BOOLEAN`, which has no dictionary), and `RLE` levels. Not yet read, and returned as `Unsupported` naming the encoding: `RLE` boolean values and the deprecated `BIT_PACKED` levels, `DELTA_BINARY_PACKED`, and `BYTE_STREAM_SPLIT` (Step 3b), `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY` (Step 3c), and ALP (Step 3d).
- **Stored form and output form.** A chunk's values have a stored form, how its PLAIN and dictionary pages hold a value (fixed width, bits, or length-prefixed byte arrays), and an output form, what a read writes (`ValuesLayout`). `Chunk::new` chooses both once from the physical and logical type, with the conversion between them if they differ (`Conversion`: `INT96` to nanoseconds, or a decimal from a fixed width or from byte arrays to 16 or 32 bytes). Framing, page size checks, and skips go by the stored form; decoding writes the output form. Nothing past `Chunk::new` looks at a type again, and each decode step branches once on the form.
- **Conversions.** A PLAIN page is converted as it is decoded (`src/column/conversion.rs`), each value written once to its row: straight into the rows when they have no nulls, and otherwise a block of dense values converted onto the stack and spread over the rows. The kernels (`src/kernel/convert.rs`) are one fixed-size load, byte swap, and arithmetic shift a decimal, and one multiply-add an `INT96`; the last values of an input go through a stack copy, so borrowed input needs no padding. A dictionary is converted once as it is loaded, and its data pages gather converted entries as any fixed-width dictionary's do, so a converted dictionary costs what an unconverted one of the output width costs. Compressed converted pages always go through the scratch: their stored bytes are not the output.
- **Widths known at run time, and the ones specialized.** Fixed-width kernels take a width known only at run time, so a `FIXED_LEN_BYTE_ARRAY` of any width is read without new code; values up to 32 bytes are copied as one fixed 32-byte block, without a call. A constant width is kept only where a benchmark showed a large win: 4 and 8 (the numeric types), 16 for spreading and dictionary gather (UUIDs and 16-byte decimals), and 2 for spreading (float16). Each is one `match` arm over the same kernel. Widths 12 and 32 stay general until a workload asks ([`column-read.md`](../perf/column-read.md)).
- **Hybrid decoder.** Plain state: the current run (repeated value or bit-packed groups) and what is left of it. A repeated run is filled or skipped in one step. Bit-unpacking is one function per bit width, chosen once per run; the last partial group is copied to the stack first, so borrowed input never needs padding. A run header of zero ends the values, as arrow-rs and Arrow C++ read it (fastparquet pads pages with zero bytes): a value asked for past it is an error, not decoded padding.
- **Definition levels (maximum 1).** A bit-packed group is already validity bits: it is copied with a shift and counted with a popcount. A repeated run is a fill. A page whose levels are one repeated run of 1 is known to have no nulls from its first run header. The footer's `null_count` is never used to skip levels.
- **PLAIN fixed-width.** A copy. For a nullable column, dense values are spread into their rows by the validity bits: a branch-free 8-row table for a constant width, and one copy per run of valid rows for any other.
- **PLAIN booleans.** The page's bits are already the output's bit order, so required rows are a shifted bit copy from the page's bit to the batch's bit, which may differ. For a nullable column the dense bits are deposited over the valid rows (`spread_bits`), 56 rows at a time through a byte table indexed by each validity byte and the bits it takes; with no branch on the bits, its cost does not follow the count of valid rows, as a loop per valid row's did, and the levels, not the deposit, now bound a nullable read. Compressed boolean pages are not decompressed into the output: that would need the batch to start on a byte, and the copy it saves is an eighth of the scratch.
- **PLAIN byte arrays.** Decoded into Arrow 32-bit offsets and contiguous string bytes (`src/kernel/byte_array.rs`), using 32-byte fixed-block copies for short strings, an 8-wide constant-length guess-and-verify fast path, nullable offset spreading through the same 256-entry table that spreads fixed-width values, and ASCII-fast-pathed `simdutf8` + continuation-byte boundary validation; see "Short strings" below for the measured verdicts.
- **Dictionaries.** A dictionary page is a PLAIN page of required values, read through the same `ActivePage` as a data page: into the caller's buffers by `read_dictionary` when codes are wanted, and otherwise into reader-owned storage rounded up to a power of two, so `index & (capacity - 1)` is in range by construction and safe Rust drops the bounds check. Indices are still validated: not at all when the bit width alone proves them in range, otherwise once per block by their maximum. A dictionary is held in its output form, so a converted type's entries are converted once here; storage for them is allocated only once the stored bytes are at hand, since a converted entry can be many times its stored size.
- **One path per step.** `read` has one page loop for every value kind and encoding (`ColumnReader::read_pages`), a page has one way of becoming ready (`PendingPage::prepare`), and levels become validity bits in one place (`decode_levels` in `src/column/page.rs`). What differs between fixed-width values, bits, dictionary codes, and byte arrays is one `match` per decode step, and how a row takes up the values buffer (bytes, a bit, or a varying size) is one internal fact the read path branches on once per step: a bitmap is handed whole to every step, which finds its rows at a bit offset, as validity does. A nullable batch of byte arrays, PLAIN or dictionary, decodes its dense values first and then spreads their offsets over the null rows; when the values buffer fills, the same spread stops at the row that did not fit.
- **Scalar code only.** Kernels are written as clean fixed-block loops and checked with `cargo xtask asm`. Explicit SIMD waits for a profile that asks for it.

## Short strings

A PLAIN page of byte arrays is a chain: each value's position is known only after the length before it has been read. Walked one value at a time, that costs a load and an add per value however the loop is written, which bounds short strings far below copy speed. Each design below was measured against the plain walk on the 64 MiB corpus (full results in [`docs/perf/column-read.md`](../perf/column-read.md)):

1. **Copy without a branch per value (KEPT).** A string of up to 32 bytes is copied as a fixed 32-byte block when 32 bytes remain on both sides, with an exact copy at the tail. It removed the `memmove` that took 88% of the time: -80.7% on `byte_array_short/read`.
2. **Guess the offsets, then verify them.**
   - **Constant length (KEPT).** When the first three values share a length in `1..=32`, 8 length prefixes are checked at once and 8 blocks copied (`decode_const_len_blocks`), falling back on any mismatch: -61.1% on `byte_array_const/read`, with no cost to variable-length strings.
   - **Scanning for `[len, 0, 0, 0]` prefixes (REJECTED).** +222% on `byte_array_short/read`. After the block copy, the plain walk is already at the L1 load-to-use floor, about 5.8 cycles a string.
3. **Dictionary entries in fixed slots (KEPT).** When every entry of a `BYTE_ARRAY` dictionary is at most 32 bytes (and there are at most 65,536), `DictionaryBuffer` also keeps each in a 32-byte slot, so a row is one slot copy with no `[start, len]` lookup: -28.6% on `byte_array_dict_short/read`, -19.4% on `byte_array_dict_nullable_half/read`.
4. **Decompress into the output and compact in place (REJECTED).** +0.2%, noise. Unlike fixed-width values, strings still need every prefix read and every byte moved, and the scratch is already in L2.
5. **Not doing the work.** Dictionary codes skip materialization (79 GiB/s on `byte_array_dict_short/read_codes`), and `DELTA_LENGTH_BYTE_ARRAY` (Step 3c) stores lengths apart from bytes, so a page is one copy and one running sum. Parkay's writer should prefer it for strings it does not dictionary-encode.

Views into page bytes would avoid the copy too, and stay deferred as decided.

## Tests and oracles

- **Integration tests** are in `tests/integration/columns/`: fixtures written by arrow-rs, compared value for value with what was written and with arrow-rs's reader. Each Step 3a type has its own file (`boolean.rs`, `fixed_len_byte_array.rs`, `int96.rs`, `decimal.rs`) covering required and nullable chunks, V1 and V2 pages, PLAIN, dictionary (materialized and as codes), and fallback to PLAIN where the type has a dictionary, skips, reads from short input, undersized outputs, the encodings and columns turned away, and the output wrapped as an Arrow array (`Boolean`, `FixedSizeBinary`, `Timestamp`, `Decimal128`/`Decimal256`) without a copy. Converted types are compared with arrow-rs's own conversion: its `INT96` nanoseconds, out-of-range dates wrapping as they do there, and its decimal sign extension. Reading every supported column of parquet-testing is added once enough of the format is read for those files to have supported columns.
- **Generated streams.** Test-only generators pick a random list of runs and serialize it, producing legal streams arrow-rs never writes (runs of length 1, padded final groups, every bit width). These are not encoders and make no encoding choices. Real encode kernels are built with the writer and get their own benchmarking and profiling.
- **Fuzzing.** Targets for the page header and for column reads compared with arrow-rs (`column_read_arrow_diff`, every physical type, converted ones against arrow-rs's conversion). `examples/fuzz_corpus.rs` seeds it with parquet-testing's small files and with small written files of each Step 3a type in several layouts (required and nullable, V1 and V2, codecs, PLAIN, dictionary, and fallback).
- **Benchmarks** (`benches/column.rs`, fixtures in `bench-support/src/columns.rs`) touch every output byte, report decoded bytes per second, and compare against arrow-rs and the floors in the cost sketch. A fixture is added with each piece of the reader.

## Decided (2026-11-25, updated 2026-11-30)

- Output buffers are byte slices.
- Dependencies: `crc32fast`, `zstd`, `snap`, `lzzzz`, `libdeflater`, `brotli-decompressor`, and `simdutf8`; as dev-dependencies, `arrow-array` with `arrow-buffer` (for the test that wraps the core's output as Arrow arrays).
- Crate-wide `deny(unsafe_code)` stays, and encoded blocks stay internal.
- The older `PLAIN_DICTIONARY` encoding is in scope.
- No threading in this phase.
- `Request::with_data_page_encodings` stays a request of its own ([`docs/perf/data-page-encodings.md`](../perf/data-page-encodings.md)).
- The cost of finding a page, about 40 ns, is left as it is until a profile of a realistic file shows it ([`docs/perf/column-read.md`](../perf/column-read.md)).
- The short-string designs kept and rejected are those in "Short strings" above.

Settled by Step 3a (2026-11-30):

- **Every type reads into Arrow's layout for its type, converting only where the layouts differ** ("The column layout"). The conversion is chosen once per chunk in `Chunk::new`; a dictionary is converted once, not its rows.
- **`INT96` reads as 8-byte nanoseconds since the Unix epoch, wrapping outside the years 1677 to 2262.** That is what arrow-rs reads by default, so the two agree value for value, and nanoseconds are Arrow's usual timestamp unit. A coarser unit for dates outside that range would be a second conversion, added if a caller needs it (noted at `Conversion::Int96ToNanoseconds`).
- **A decimal's output width is chosen by its precision:** 1 to 38 digits read as 16 bytes (`Decimal128`), 39 to 76 as 32 bytes (`Decimal256`), as Arrow sizes them. A precision outside `1..=76` is `Unsupported::LogicalType`: no Arrow decimal holds it.
- **A decimal in a `FIXED_LEN_BYTE_ARRAY` wider than its precision's integer is unsupported.** The format allows one, but no writer pads a decimal past the bytes its precision needs; reading one would mean checking that the extra high bytes are only sign extension. A ceiling, noted in `Chunk::new`.
- **Decimals in `INT32` and `INT64` are read as they are,** 4 or 8 bytes, Arrow's `Decimal32` and `Decimal64`: no conversion, and no widening to 16 bytes, which a caller wanting `Decimal128` does itself.
- **A `FIXED_LEN_BYTE_ARRAY` with `type_length` 0 is unsupported** (`Unsupported::PhysicalType`). No writer emits one, and a zero stride would need special cases in every size check and kernel.
- **An empty `BYTE_ARRAY` decimal reads as zero, and one longer than its integer is an error** (`ReadError::DecimalTooWide`), not truncated. Zero is what arrow-rs reads for an empty value; a longer value cannot be represented without losing digits.
- **Constant widths are kept only where measured** (4, 8, 16, and 2 for spreading), as "Decoding" says.
