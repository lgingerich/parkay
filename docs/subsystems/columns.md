# Column reads (`src/primitives/`, `src/page/`, `src/encoding/`, `src/column/`)

> **Status: Steps 2, 3 (3a–3d), and 4a complete (2026-11-28 through 2026-12-02).** Step 2 (page framing and the first column slice), all of Step 3 (remaining physical types, numeric encodings, byte-array delta encodings, and `ALP`), and Step 4a (optional structs: definition levels above 1 without repetition, per-leaf ancestor validity thresholds) of the order of work in `docs/design.md` are built, benchmarked, and differentially fuzzed against `arrow-rs`. The cost sketches and all measurements are in [`docs/perf/column-read.md`](../perf/column-read.md). Repeated data (Step 4b: lists, maps, repetition levels) is next: its design is proposed in "Repeated data (Step 4b): design" below and awaits review.

What this phase adds: given the bytes of one column chunk, the core splits them into pages, verifies and decompresses them, and decodes flat and optional-struct columns of every physical type into buffers the caller owns. The one canonical read path is the point of the phase; the public API below is the thinnest surface that exposes it.

## Where this stands

| Piece | State |
|---|---|
| Page-header decoder (`src/page/wire.rs`), for every page type | Built |
| Page framing checks (`src/page/header.rs`, `src/page/body.rs`): sizes, value counts, a page inside its chunk, `Limits::page_size_max` | Built |
| Reading and skipping required `INT32`, `INT64`, `FLOAT`, `DOUBLE`, PLAIN and uncompressed, version 1 and 2 pages | Built, at the copy floor |
| Snappy (`snap`), Zstd (`zstd`), LZ4 raw (`lzzzz`), and LZ4 in the Hadoop framing (with legacy raw-block fallback), behind one slice-based codec interface, with `Codecs`; a page that fits the batch decompressed straight into it; a skipped page never decompressed | Built, measured at the codecs' floors |
| Page CRC-32 checksum verification (`crc32fast`) with `ReadOptions` (on by default); skipped pages never hashed | Built |
| Compile-time checks (`src/lib.rs`) that the reader, `Codecs`, `ReadOptions`, error types, and metadata can move between threads | Built |
| Short input reported as the byte range still needed | Built |
| Tests through the public API against arrow-rs (`tests/integration/columns/`) and hand-built raw-page edge cases (`tests/integration/raw_pages/`), and the output wrapped as an Arrow array without a copy | Built |
| Benchmark target `column`, against arrow-rs, a copy floor, and decompression floors | Built |
| Nullable flat fixed-width columns (`INT32`, `INT64`, `FLOAT`, `DOUBLE`, PLAIN, V1 & V2, all codecs, skipping): 1-bit RLE/bit-packed levels to Arrow validity bitmap, dense-to-row spreading, validity + null count in `ColumnOutput` / `Progress` | Built, measured against arrow-rs |
| PLAIN `BYTE_ARRAY` columns (required & nullable, V1 & V2, all codecs, skipping): 32-bit offsets in `ColumnOutput`, `Stopped::OutputFull { needed }`, UTF-8 validation (`simdutf8`) in `ReadOptions`, zero-copy Arrow `StringArray` / `BinaryArray` handoff | Built, measured 1.4–19.8x vs arrow-rs |
| Dictionaries and dictionary codes (`RLE_DICTIONARY` / `PLAIN_DICTIONARY`, general RLE bit widths `0..=32`, `read_dictionary`, dictionary-code option in `ReadOptions`, fixed 32-byte short-string dictionary slots) | Built, measured vs arrow-rs (up to 6.8x materialized, 79 GiB/s codes) |
| The value model (Step 3a): a run-time value width (`ValueWidth`, never 0), and a chunk's stored form and output form (`ValueForm`, with any `Conversion` between them) chosen once in `Chunk::new`; `Chunk::values_layout` (`ValuesLayout::{Fixed, Bitmap, Variable}`) in place of `value_size` | Built |
| `FIXED_LEN_BYTE_ARRAY` of any `type_length` above 0, read as stored (required & nullable, PLAIN & dictionary, V1 & V2, all codecs, skipping) | Built, at the copy floor for required PLAIN |
| PLAIN `BOOLEAN` into an Arrow bitmap (required & nullable, V1 & V2, all codecs, skipping, appended at any bit) | Built, measured vs arrow-rs |
| `INT96` converted to 8-byte nanoseconds since the Unix epoch (PLAIN & dictionary) | Built, measured vs arrow-rs |
| Decimals in `FIXED_LEN_BYTE_ARRAY` and `BYTE_ARRAY` converted to 16- or 32-byte little-endian integers (PLAIN & dictionary) | Built, measured vs arrow-rs |
| `BYTE_STREAM_SPLIT` for every type that allows it (`INT32`, `INT64`, `FLOAT`, `DOUBLE`, `FIXED_LEN_BYTE_ARRAY` as stored or as decimals; Step 3b) | Built, measured vs arrow-rs |
| `DELTA_BINARY_PACKED` `INT32` and `INT64` (Step 3b) | Built, measured vs arrow-rs |
| `RLE` `BOOLEAN` values into an Arrow bitmap, version 1 and 2 pages (Step 3b) | Built, measured vs arrow-rs and PLAIN booleans |
| Deprecated `BIT_PACKED` definition levels in V1 pages (1-bit and multi-bit MSB-first), and V2 pages of non-repeated columns that store repetition-level bytes (Steps 3b, 4a) | Built (legacy tolerance, not measured) |
| `DELTA_LENGTH_BYTE_ARRAY` for `BYTE_ARRAY` as strings/binary and as decimals (Step 3c) | Built, measured 2.4–10.8x vs arrow-rs |
| `DELTA_BYTE_ARRAY` for `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY` as stored or as decimals (Step 3c) | Built, measured 4.7–19.1x vs arrow-rs |
| `ALP` (`ALP = 10`) for `FLOAT` and `DOUBLE` (Step 3d) | Built, measured 1.09–1.94x vs arrow-rs (33.2 GiB/s `DOUBLE`, 22.4 GiB/s `FLOAT`) |
| Optional structs (Step 4a): definition levels `2..=255` without repetition, `AncestorValidity` attached via `ColumnOutput::with_ancestors`, single-pass leaf + ancestor validity decoding (`ByteRleDecoder` runs into `column/levels.rs`, direct 2-bit bit-planes, SWAR `bytes_ge_mask_64`, inline `BitCursor`), exact `OutputFull` rollback for ancestors, zero-copy Arrow `StructArray` handoff | Built, measured 1.02–1.29x vs arrow-rs (15.6–16.4 GiB/s mixed, 10.9–11.1 GiB/s mostly-valid) |
| `src/primitives/`, `src/encoding/`, & `src/column/layout/` (Layer 1 primitives: ULEB128/zigzag varint, LSB bit-unpacking for `u8`/`u32`/`u64`, `BitCursor`, SWAR `bytes_ge_mask_64`, `BitMaskSlice`, fixed-width/bit/offset spreading; Layer 2 pure wire decoders with zero Arrow knowledge: `rle/`, `plain.rs`, `byte_stream_split.rs`, `delta_binary_packed.rs`, `delta_length_byte_array.rs`, `delta_byte_array/`, `alp.rs`; Layer 3 Arrow layout layer in `src/column/layout/`: nullable block staging in `blocks.rs`, 32-bit offsets + `simdutf8` in `byte_array.rs`, `INT96`/decimal conversions in `convert.rs`, and power-of-two dictionary storage/gather/narrow codes in `dictionary.rs`; per-encoding page cursors in `src/column/page/values/`; internal decode errors in `src/column/errors.rs`) | Built |
| Fuzz targets for the page header and column reads | Built (`page_header_arrow_diff`, `column_read_arrow_diff` in `fuzz/fuzz_targets/`, seeded by `examples/fuzz_corpus.rs`); column reads of every physical type, encoding, and optional-struct nesting depth (including ancestor validity bitmaps) are compared with arrow-rs, converted types against arrow-rs's own conversion, except `BIT_PACKED` levels, which arrow-rs reads in the other bit order |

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
// For a leaf inside optional structs, attach ancestor bitmaps with `.with_ancestors(&mut ancestors)`.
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
| Validity (leaf & ancestor structs) | One bit per row, least significant bit first, 1 = present. Parquet's bit-packed definition levels of maximum 1 use the same bit order; for an ancestor struct with threshold `T` (that group node's `Node::definition_level_max()`), bit `i` is 1 iff row `i`'s definition level `>= T`. |
| Fixed-width values | Rows packed back to back, little-endian. A null row's bytes are unspecified. `FIXED_LEN_BYTE_ARRAY` read as stored is fixed-size binary: `type_length` bytes a row, in the order stored. |
| Bitmap values (`BOOLEAN`) | One bit per row, in the validity layout: `row_count.div_ceil(8)` bytes. A null row's bit is unspecified. |
| String values | Every string's bytes back to back, plus `rows + 1` offsets as 32-bit little-endian integers. A null row repeats the previous offset. |
| Dictionary codes | One code per row in the narrowest of 8, 16, or 32 bits that holds the dictionary, plus the dictionary itself in the fixed-width or string layout above (converted, for the types that convert). |

- **32-bit string offsets only.** One batch holds at most 2 GiB of string bytes; a batch that would exceed it is cut short through the "output full" result. 64-bit offsets (Arrow's `LargeUtf8`) are deferred, not designed out: they would be a second offset width in the same layout.
- **Conversions only where the layouts differ.** `INT32`, `INT64`, `FLOAT`, `DOUBLE`, and their logical types (dates, timestamps, unsigned integers, and decimals in `INT32` or `INT64`, Arrow's `Decimal32` and `Decimal64`) are already in Arrow's layout, as is `FIXED_LEN_BYTE_ARRAY` read as stored (`FixedSizeBinary`; UUIDs and intervals, and float16, whose 2 bytes are already little-endian and need no conversion). PLAIN `BOOLEAN` is already a bitmap in Arrow's bit order, so it is a shifted bit copy, not a conversion. Two kinds of value are converted: `INT96` to 8-byte signed nanoseconds since the Unix epoch (`Timestamp(Nanosecond)`), and decimals in `FIXED_LEN_BYTE_ARRAY` and `BYTE_ARRAY` (big-endian two's complement) to 16- or 32-byte little-endian integers (`Decimal128`, `Decimal256`): PLAIN values as they are decoded, and a dictionary once as it is loaded.
- **Nested data extends the layout, not replaces it.** Optional structs add ancestor validity bitmaps (Step 4a), and repeated lists/maps add offsets buffers (Step 4b), both of which this layout already has.

### Output buffers are byte slices (decided 2026-11-25)

Every output buffer is `&mut [u8]`, including fixed-width values, bitmaps, offsets, and codes.

- **Why:** This is the raw-bytes core taken literally. Primitives and decoders are written once per byte width over `[[u8; W]]` (through `as_chunks`), or once for a width known only at run time, so `INT32`, `FLOAT`, and dates share one path with no `unsafe` and no trait, and a `FIXED_LEN_BYTE_ARRAY` of any width needs no new code. Reading PLAIN fixed-width values is a single copy. The output is well defined on every host. Arrow's own buffers are byte buffers, so the adapter passes them straight in.
- **Cost:** A caller holding a `Vec<i64>` must view it as bytes (for example with `bytemuck`) to pass it in. The Arrow adapter and the scanner hide this; a caller using the core directly does not get it for free.
- **Rejected:** typed slices (`&mut [i32]`, `&mut [f64]`, …) behind a sealed trait. Safe Rust cannot view `&mut [f32]` as `&mut [u32]`, so every kernel would be compiled once per type instead of once per width, and the public API would grow a type parameter.

### Buffer ownership

The core never owns its output: it writes into slices the caller provides. Whether the Arrow adapter pools buffers or allocates per batch is undecided and is settled at Step 6 with measurements. Either choice leaves the core's API unchanged.

## Public API

Private fields and `pub fn` accessors throughout, as in `metadata`. All of it is built. `ColumnReader` also has `is_dictionary_codes`, `dictionary_code_size`, and `dictionary_value_count` for a caller reading codes.

One behaviour is settled by the code and not stated below: `read` fails with `ReadError::OutputTooSmall` (or `ReadError::OffsetsTooSmall` / `ReadError::ValidityTooSmall` / `ReadError::AncestorValidityTooSmall`), and reads nothing, when the fixed-sized output buffers (fixed-width values, bitmaps, offsets, leaf validity, or any ancestor validity) cannot hold the rows already in them plus the rows asked for. It does not read fewer rows silently. For variable-width `BYTE_ARRAY` values, `output.values` may be smaller than the strings in `row_count`: `read` writes as many whole rows as fit and stops with `Stopped::OutputFull { needed }`, letting the caller either flush the batch or grow `output.values` and continue.

- **`Chunk`** — what the reader needs to know about one column chunk, copied out of the schema and footer: physical type, definition level maximum (`u8`), codec, value count, byte range, whether every data page is dictionary-encoded, and how its values are stored and written (chosen once here, from the physical and logical type). Building it fails with `ChunkError::Unsupported` for a column inside a repeated group (`repetition_level_max() > 0`, `Unsupported::Nested`), a `FIXED_LEN_BYTE_ARRAY` with `type_length` 0 (`Unsupported::PhysicalType`), or a decimal no Arrow decimal holds or stored wider than its integer (`Unsupported::LogicalType`); see "Decided".
  - `values_layout()` returns `ValuesLayout`, which says how a read lays out the rows in `output.values`: `Fixed { value_size }` (bytes a row, after any conversion), `Bitmap` (`BOOLEAN`), or `Variable` (`BYTE_ARRAY` other than decimals, with offsets). Callers size their buffers by it. It replaced `value_size`, which could not describe a bitmap. When reading dictionary codes, it is the layout of the dictionary that `read_dictionary` writes.
- **`ColumnReader`** — the decoding state and scratch for one column.
  - `begin(&chunk, &limits, options)` starts a chunk. `options` (`ReadOptions`) carries what the caller chooses explicitly: whether checksums are verified (default on), whether string bytes are validated as UTF-8, and the output form (values or dictionary codes).
  - `read(bytes, &mut codecs, &mut output, row_count) -> Result<Progress, ReadError>` decodes up to `row_count` rows, crossing page boundaries as needed, and writing any ancestor validity bitmaps attached to `output` in the same pass over definition levels.
  - `skip(bytes, row_count)` passes over rows without decoding them. It reads page headers and nothing else: no page body is fetched, checksummed, or decompressed, and the dictionary page is passed over. Rows skipped partway into a page are counted, and the page's decoders catch up when a later `read` prepares that page, so a page skipped through in pieces costs what a page skipped whole does. A page that is malformed past its header is reported by the `read` that needs it, not by `skip`. Every decoder supports passing over values from the start, because selection-aware reads (Step 5b) depend on it. It takes no `Codecs`, since it never decompresses.
  - `read_dictionary(bytes, &mut codecs, &mut output)` decodes the dictionary page into the caller's buffers when the caller asked for codes, in the chunk's `values_layout`: `INT96` and decimal entries converted, as rows are, so codes index the values a materialized read would write.
- **`ChunkBytes<'a>`** — a slice of the file plus the file offset it starts at.
- **`ColumnOutput<'a, 'b>`** — the caller's buffers for one batch: values, optional offsets, optional leaf validity, optional slice of `AncestorValidity<'b>` (attached via `with_ancestors(&mut ancestors)` and inspected via `ancestors()`), and the counts already written (`row_count`, `null_count`, `values_size`). Each call appends after those rows, so one batch can be filled from several pages, several calls, or several column chunks; a bitmap (leaf or ancestor) is appended at whatever bit the last call ended, keeping the bits before it. A write clears the bits after its last row in that row's byte to `0` and leaves later bytes alone. Arrow's format leaves those bits unspecified, but they come out as arrow-rs's `BooleanBufferBuilder` keeps them (`0`) and as Arrow C++'s `FirstTimeBitmapWriter`, which Parquet C++ builds list validity with, leaves them; a caller that keeps data there must save it itself (`BitCursor` in `src/primitives/bitmap.rs`). `values_size` is the bytes holding the rows so far, which for a bitmap is `row_count.div_ceil(8)` however many calls wrote them. A required column passes no validity buffer.
- **`AncestorValidity<'a>`** — one optional ancestor struct's validity buffer (`threshold: u8`, `bitmap: &'a mut [u8]`, `null_count: u32`) with `new(threshold, bitmap)`, `threshold()`, and `null_count()`. Bit `i` is set to 1 when row `i`'s definition level is `>= threshold`; a caller passes the struct group's `Node::definition_level_max()` as `threshold` (validated to `1..=chunk.definition_level_max()`). One nominated leaf under an optional struct populates the struct's validity bitmap without decoding sibling leaves' levels for that struct. `null_count` accumulates across calls into the same batch.
- **`Progress`** — rows written, how many were null, and why the call stopped: the rows asked for were written, the chunk ended, more input bytes are needed (with the range), or the values buffer is full (`Stopped::OutputFull { needed }`, reporting the bytes needed for the next string or remaining page).
- **`Codecs`** — the decompressors' reusable state.
- **`Limits`** gains `page_size_max`: the decompressed size of one page, checked before the reader's scratch is grown to hold it. A dictionary is a page, so it needs no limit of its own.
  - The Parquet format sets no limit on a page or its header. The only bound is the wire type: both page sizes are signed 32-bit integers. The default is therefore that maximum, which rejects nothing a well-formed file can hold; a caller reading untrusted files lowers it. If the limit proves to have no use it is removed.
  - A page header gets no limit. It is parsed in place and allocates nothing, and it cannot extend past the chunk's byte range, which was checked against the file.

Behaviours worth stating:

- **Validity is always written when a validity buffer is passed.** `Progress` reports the null count, so a caller can drop a bitmap that is all ones. Writing bits only after the first null saves at most one bit per row of output and complicates batches filled over several calls; revisit only on a measurement.
- **Variable-width `BYTE_ARRAY` stops cleanly on `Stopped::OutputFull`.** When `output.values` does not have room for the next string (or would push 32-bit offsets past `i32::MAX`), `read` stops before consuming that row, keeps all rows already decoded in `output` (rewinding definition levels to the exact row and restoring every ancestor validity bitmap's null count to match only the kept rows), and returns `Stopped::OutputFull { needed }` with an upper bound for the remaining page bytes (at least the next string's length).
- **Dictionary codes are offered per chunk, never per page.** Codes are available only when the footer's `encoding_stats` show every data page is dictionary-encoded; otherwise the caller gets values. If a chunk that claimed this turns out to hold a plain page, the read fails: an error, not wrong data. A caller that wants codes asks `Metadata::extract` for them with `Request::with_data_page_encodings` and reads `Location::data_page_encodings`. A `BOOLEAN` chunk never reads as codes: the format gives it no dictionary, so a footer claiming one is not believed, and a dictionary page in it is an error (`ReadError::UnexpectedDictionary`).
- **Errors (`src/errors.rs`, re-exported from `column`; internal column-decode errors in `src/column/errors.rs`).** `PageError` holds page framing, header, checksum, V1 truncated-levels framing (`LevelsTruncated`), and decompression failures only; column-level semantic checks (`ValueCount`, `ValuesSize`, `SizesDiffer`, `LevelsInvalid`, `DictionaryMissing`, `UnexpectedDictionary`, `DictionaryFallback`, `EncodingNotAllowed`, `InvalidAncestorThreshold`, `AncestorValidityTooSmall`) live directly on `ReadError`.
  - Step 3a: `Unsupported::LogicalType` (from `Chunk::new`, above) and `ReadError::DecimalTooWide { offset, value_size, value_size_max }`, for a `BYTE_ARRAY` decimal longer than its integer, from a data page or from `read_dictionary`.
  - Step 3b: `ReadError::EncodingNotAllowed { offset, encoding }`, for a data page whose values are in an encoding the format restricts to other physical types (`BYTE_STREAM_SPLIT` outside `INT32`, `INT64`, `FLOAT`, `DOUBLE`, and `FIXED_LEN_BYTE_ARRAY`; `DELTA_BINARY_PACKED` outside `INT32` and `INT64`; `RLE` values outside `BOOLEAN`; a dictionary encoding in `BOOLEAN`): a malformed page, not an unsupported one, reported when its header is read, by `read` or `skip`. `ReadError::Delta { offset, source }` with `DeltaError`, for a malformed `DELTA_BINARY_PACKED` stream or one whose value count disagrees with its page. `ReadError::DictionaryFallback` covers every page that is not dictionary-encoded in a chunk read as codes, not only PLAIN ones. Malformed `RLE` boolean values are `ReadError::Rle`, as malformed levels are.
  - Step 3c: `ReadError::EncodingNotAllowed` also covers `DELTA_LENGTH_BYTE_ARRAY` outside `BYTE_ARRAY` and `DELTA_BYTE_ARRAY` outside `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY`. `DeltaByteArrayError` holds what is wrong with either encoding's values against their lengths: `LengthCounts { prefix_count, suffix_count }`, `NegativeLength { length }`, `PrefixTooLong { prefix_size, previous_size }`, `FixedValueSize { expected, found }`, and `Truncated`, surfaced through `ReadError::DeltaByteArray`. A malformed length stream is a `DeltaError` (`ReadError::Delta`), as any `DELTA_BINARY_PACKED` stream's is, and a decimal too wide is `ReadError::DecimalTooWide`, as a PLAIN one's is.
  - Step 3d: `ReadError::EncodingNotAllowed` also covers `ALP` outside `FLOAT` and `DOUBLE`. `AlpError` (`<= 12` bytes) holds malformed header, offset-table, vector-size, exponent/factor, bit-width, exception-bounds, and value-count errors, surfaced through `ReadError::Alp`.
  - Step 4a: `ReadError::InvalidAncestorThreshold { index, threshold, max }` when an `AncestorValidity` entry has `threshold == 0` or `threshold > max`, and `ReadError::AncestorValidityTooSmall { index, threshold, needed, found }` when an ancestor bitmap cannot hold `row_count + rows` bits. Both name the offending ancestor index and fail before reading any rows. Out-of-range definition levels (`level > definition_level_max`) fail with `ReadError::Rle` (`RleError::ValueOutOfRange`).

## Module layout

| Path | Visibility | Contents |
|---|---|---|
| `src/primitives/` | `pub(crate)` | Format-agnostic bit/byte primitives: ULEB128/zigzag varints (`varint.rs`), LSB bit-unpacking (`bitpack.rs`, `u8`/`u32`/`u64`), bitmap fills/copies over one borrow-free `BitCursor`, SWAR `bytes_ge_mask_64`, and `BitMaskSlice` (`bitmap.rs`), fixed-width/bit/offset spreading (`spread.rs`), and fixed-block byte copies (`bytes.rs`). |
| `src/page/` | `pub(crate)`, exposed through `internals` | Page framing (`PageError` only): `wire.rs` (`PageHeader` Thrift decoder), `header.rs` (parsed header types), `body.rs` (V1/V2 CRC-32 verification, decompression into scratch or caller output, and named `PageLayout` section framing via `frame_v1_body`/`frame_v2_body`; encoding-specific sub-headers stay inside the values slice), and `codec.rs` (`Codecs` interface). |
| `src/encoding/` | `pub(crate)` | Pure Parquet wire decoders (zero Arrow knowledge, zero `simdutf8`): `mod.rs` (`ValueWidth`, `ByteArrayTruncated`, `DeltaValuesError`, length helpers), `rle/` (one `HybridCore` run state and run-header parser under the 1-bit `BitRleDecoder`, the `2..=8`-bit `ByteRleDecoder` yielding `ByteRun`s with direct 2-bit bit-planes, the cold V1 MSB `BitPackedMsb` for `1..=8` bits, and the `0..=32`-bit dictionary `IntRleDecoder`; no notion of what a level means), `plain.rs` (raw PLAIN slicing/skipping), `byte_stream_split.rs` (dense/spread stream interleaving), `delta_binary_packed.rs` (`DeltaDecoder`), `delta_length_byte_array.rs` (`DeltaLengthByteArrayDecoder`), `delta_byte_array/` (`mod.rs`, `fixed.rs`), and `alp.rs` (`AlpDecoder`). |
| `src/column/` | `pub` | Thin chunk orchestration and Arrow physical-layout materialization: `batch.rs` (`BatchTarget`: caller-buffer validation, per-step slicing, and commit), `chunk.rs` (`Chunk`, `ValuesLayout`, `ChunkPlan`, private `ValueForm`), `errors.rs` (internal `DecodeError` and `DecimalByteArrayError`), `layout/` (`mod.rs` with `ValuesTarget`/`Step`/`ValuesDecode`/`CodesDecode`/`PageValues`/`SlotValidity` and the checked PLAIN advances, `blocks.rs` single canonical nullable dense-block staging drivers, `byte_array.rs` 32-bit offsets + `simdutf8` validation, `convert.rs` `INT96`/decimal conversions, `dictionary.rs` power-of-two `DictionaryBuffer`/gather/short-string slots/narrow codes), `options.rs` (`ReadOptions`), `output.rs` (`ChunkBytes`, `ColumnOutput`, `AncestorValidity`, `Progress`, `Stopped`), `levels.rs` (`PageLevels`, `LevelsTarget`: level classification by the first run, the sole writer of leaf and ancestor validity bits, and `OutputFull` level rewind via `rewind_step`), `page/` (`header.rs`: `PageEncoding`, `PageFormat`, `parse_page_header` and the size checks a header and a page's levels allow; `prepare.rs`: `StoredBody`, `PendingPage` (which records how a page's definition levels are stored, if it has any) and its one `prepare` sequence with CRC, decompression, and raw V1/V2 framing via `crate::page`; `values/`: `ValuesState`, the one `match` per decode step, encoding-specific sub-headers like the 1-byte dictionary `bit_width` and 4-byte `RLE` `BOOLEAN` length prefix, and a cursor per encoding in `plain.rs`, `split.rs`, `delta.rs`, `alp.rs`, and `rle_boolean.rs`; `mod.rs`: `ActivePage`, `ReadyPage`, `ReaderBuffers`, `StepTarget`, and lazy dictionary loading through `ActivePage::load_dictionary`), and `reader.rs` (`ColumnReader`: public calls, page walk, and dictionary lifecycle). Public error types live in `src/errors.rs` and are re-exported here alongside `Codecs`. |

- `src/thrift/` stays protocol-only. The page header needs nothing new from it.
- Format-wide enums (`Encoding`, `CompressionCodec`, `PhysicalType`, `LogicalType`) live in `src/types.rs` (Layer 0) and are re-exported from `metadata/`.

## Page framing

- **Header.** One Thrift struct with no length prefix in front of every page: page type, compressed and uncompressed sizes, an optional checksum, and a nested header for the page type. Its statistics are skipped. An index page is passed over. Unknown page types are passed over by their declared size.
- **Checks before use.** Sizes are non-negative, within `Limits`, and inside the chunk's range. A V2 page's level byte lengths fit inside the page. A page's value count does not exceed what the chunk has left.
- **Checksums.** CRC-32 of the page bytes as stored, verified by default when the header carries one.
- **V1 pages** are decompressed whole; the levels are length-prefixed inside (or, deprecated `BIT_PACKED`, `ceil(rows * bit_width / 8)` bytes with no prefix; see "Decoding"). **V2 pages** store levels uncompressed in front of the values, so levels are read in place and only the values are decompressed, and only if `is_compressed` says so. A non-repeated column has no repetition levels, so no repetition-level buffer is allocated or decoded; a nullable or optional-struct column's V2 page that stores repetition-level bytes anyway (one writer stores an empty run) is read by skipping over them once the repetition and definition levels together fit both of the page's sizes. A required column's V2 page must store no level bytes of either kind.
- **Decompression.** One internal slice-based call per codec, with the codec's context in `Codecs`. The result must be exactly the size the header declared. Uncompressed pages are decoded from the caller's bytes in place.
  - **Into the caller's buffer where the page is already the output.** A page of a required fixed-width PLAIN column that is not converted decompresses to exactly the bytes the output wants. When a batch has room for the whole page, it is decompressed straight into the output and the copy out of scratch never happens. A page that does not fit what is left of the batch, or needs decoding after decompression (levels, dictionary indices, byte arrays), goes through the reader's scratch. Measured against sending every page through the scratch, this saves up to 2% on compressible pages and makes the read ~2.5 times faster on incompressible pages across Snappy, Zstd, and LZ4 raw, where decompression is itself close to a copy ([`column-read.md`](../perf/column-read.md)). The second case is why the path is kept. A page of the writers' default 20,000 rows fits only a batch larger than that, so the common batch of 8,192 rows always takes the scratch.
  - `zstd` (via `zstd_safe::DCtx`, allocated lazily on first Zstd page), `snap`, and `lzzzz` (`LZ4_decompress_safe`) all decompress in one call into an initialized `&mut [u8]`. The reader's scratch is a `Vec<u8>` kept at its high-water length so pages after the first neither reallocate nor zero-fill.
  - Gzip goes through `libdeflater` (C libdeflate), one reused decompressor. A page is nearly always one gzip member, read in one call. Several members back to back are one valid gzip file and are read too: `libdeflater` does not report how many bytes a member took, so the next member is found by searching for the trailer (CRC-32 and size) of the one just decompressed. The optional header checksum is not verified; the data checksum is.
  - Brotli goes through the pure-Rust `brotli-decompressor`. The decoder asks an allocator for its ring buffer and tables on every stream, so `Codecs` hands it the buffers of earlier pages and takes them back, and steady-state reads allocate nothing. `Codecs` keeps what the largest page needed (at most the 16 MiB window plus tables).
  - Neither format states its decompressed size up front, so a Gzip or Brotli page larger than its header declares is reported as malformed, not as a size mismatch.
  - Read: uncompressed, Snappy, Gzip, Brotli, Zstd, LZ4 raw, and LZ4 in the Hadoop framing (with raw-block fallback for legacy writers). LZO is unsupported.
- **Encryption** has one reserved place between framing and decompression. Nothing is built.

## Decoding

- **Scope.** `BOOLEAN`, `INT32`, `INT64`, `INT96` (as nanoseconds), `FLOAT`, `DOUBLE`, `FIXED_LEN_BYTE_ARRAY` (as stored, or decimals converted), and `BYTE_ARRAY` (as bytes and offsets, or decimals converted), required, flat nullable, or inside optional structs (any depth up to `Limits::schema_depth_max`, zero repetition). Encodings: `PLAIN`, `RLE_DICTIONARY`, the older `PLAIN_DICTIONARY` (every type but `BOOLEAN`, which has no dictionary), `BYTE_STREAM_SPLIT` (the fixed-width types), `DELTA_BINARY_PACKED` (`INT32`, `INT64`), `RLE` values (`BOOLEAN`), `DELTA_LENGTH_BYTE_ARRAY` (`BYTE_ARRAY`, including decimals), `DELTA_BYTE_ARRAY` (`BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY`, including decimals), and `ALP` (`FLOAT`, `DOUBLE`); levels `RLE`, and the deprecated `BIT_PACKED` in V1 pages. Which types an encoding allows is resolved once in `parse_page_header`, and a page in an encoding its type does not allow is malformed (`ReadError::EncodingNotAllowed`). Not read as a data-page values encoding, and returned as `Unsupported`: deprecated `BIT_PACKED` values.
- **Stored form and output form.** A chunk's values have a stored form, how its PLAIN and dictionary pages hold a value (fixed width, bits, or length-prefixed byte arrays), and an output form, what a read writes (`ValuesLayout`). `Chunk::new` chooses both once from the physical and logical type, with the conversion between them if they differ (`Conversion`: `INT96` to nanoseconds, or a decimal from a fixed width or from byte arrays to 16 or 32 bytes). Framing, page size checks, and skips go by the stored form; decoding writes the output form. Nothing past `Chunk::new` looks at a type again, and each decode step branches once on the form.
- **Conversions.** A PLAIN page is converted as it is decoded (`src/column/layout/convert.rs`), each value written once to its row: straight into the rows when they have no nulls, and otherwise a block of dense values converted onto the stack and spread over the rows through `src/column/layout/blocks.rs`. The conversion loops are one fixed-size load, byte swap, and arithmetic shift a decimal, and one multiply-add an `INT96`; the last values of an input go through a stack copy, so borrowed input needs no padding. A dictionary is converted once as it is loaded, and its data pages gather converted entries as any fixed-width dictionary's do, so a converted dictionary costs what an unconverted one of the output width costs. Compressed converted pages always go through the scratch: their stored bytes are not the output.
- **Widths known at run time, and the ones specialized.** Fixed-width kernels take a width known only at run time, so a `FIXED_LEN_BYTE_ARRAY` of any width is read without new code; values up to 32 bytes are copied as one fixed 32-byte block, without a call. A constant width is kept only where a benchmark showed a large win: 4 and 8 (the numeric types), 16 for spreading and dictionary gather (UUIDs and 16-byte decimals), 2 for spreading (float16), 2 and 16 for `BYTE_STREAM_SPLIT`, and 16 for `DELTA_BYTE_ARRAY`, whose kernel blends each value in a `u128` register and whose nullable rows are spread a block at a time from a table. Each of the others is one `match` arm over the same kernel. Widths 12 and 32 stay general until a workload asks ([`column-read.md`](../perf/column-read.md)).
- **Hybrid decoder.** One run core (`HybridCore` in `src/encoding/rle/core.rs`): the current run (repeated value or bit-packed groups), what is left of it, and one run-header parser, under a thin front end per symbol width (`bit.rs` 1-bit, `byte.rs` `2..=8`-bit, `int.rs` `0..=32`-bit dictionary indices, and `bit_packed_msb.rs` for deprecated V1 `BIT_PACKED`). The decoders return what the stream holds; what a level means is decided in `src/column/levels.rs`. A repeated run is filled or skipped in one step. Bit-unpacking (`src/primitives/bitpack.rs`) is one function per bit width, chosen once per run; the last partial group is copied to the stack first, so borrowed input never needs padding. A run header of zero ends the values, as arrow-rs and Arrow C++ read it (fastparquet pads pages with zero bytes): a value asked for past it is an error, not decoded padding.
- **Definition levels (maximum 1).** Decoded by the 1-bit `BitRleDecoder` (`PageLevels::Flat`) that also decodes `RLE` boolean values. A bit-packed group is already validity bits: it is copied with a shift and counted with a popcount. A repeated run is a fill. A page whose levels are one repeated run of 1 is known to have no nulls from its first run header (`PageLevels::AllValid`); one repeated run of 0 is `PageLevels::AllNull { level: 0 }`. The footer's `null_count` is never used to skip levels.
- **Multi-bit definition levels and optional structs (maximum `2..=255`, Step 4a).** Walked by `ByteRleDecoder` (`src/encoding/rle/byte.rs`, 12 bytes, `Copy`; `PageLevels` stays 16 bytes) for bit widths `2..=8` (`bit_width_for_max`) as `ByteRun`s (`Repeated`, `BitPlanes2`, `Symbols`), which `src/column/levels.rs` checks and turns into validity in a closure inlined into the walk.
  - *Single-run page classification:* if the first RLE run covers the whole page, `PageLevels::classify` short-circuits to `PageLevels::AllValid` (if `value == max_level`) or `PageLevels::AllNull { level }` (if `value < max_level`, retaining `level` so ancestors with `threshold <= level` are filled as all-valid while deeper ancestors and the leaf are filled as all-null).
  - *Validation:* every decoded level (repeated or bit-packed) is validated `<= max_level`, failing with `ReadError::Rle` (`RleError::ValueOutOfRange`) on any out-of-range level. When `max_level == (1 << bit_width) - 1` (e.g. `max_level == 3` at 2 bits), every representable value is in range and the per-block check is skipped.
  - *Single-pass leaf + ancestor decoding:* `decode_nested` (`src/column/levels.rs`) decodes leaf validity and every attached `AncestorValidity` bitmap in one walk of the level stream, streaming up to 8 ancestors through stack-allocated 24-byte `BitCursor`s (`src/primitives/bitmap.rs`) so bit-level writes never reopen a cursor per block (more than 8 ancestors fall back to `fill_bits`/`write_word_bits`).
  - *Fast paths (all measured in [`column-read.md`](../perf/column-read.md)):*
    - For `bit_width == 2` (`max_level` 2 or 3, the common 1- or 2-level optional struct case), `ByteRleDecoder` reads raw 64-bit little-endian words directly into even/odd bit-planes via `compact_even_bits` without unpacking to `[u8; 64]`, and `ByteRun::BitPlanes2 { bit0, bit1, count }` lets the leaf and every threshold `1..=3` compute its 64-row validity word in one bitwise op (`bit0 | bit1`, `bit1`, `bit0 & bit1`).
    - For `bit_width` `3..=8`, `unpack_groups_u8` unpacks up to 64 levels onto the stack and `bytes_ge_mask_64` converts 64 bytes into a `u64` validity mask per threshold using exact 8-lane SWAR byte comparison (valid across all `0..=255` without `unsafe`).
    - The shared `primitives::varint::read_uleb128` inlines the common 1- and 2-byte run headers, and `HybridCore` reads a 1-byte repeated value inline (shared by every front end).
  - *Extension to Step 4b (repeated data):* `BitRleDecoder` and `ByteRleDecoder` decode any `1..=8`-bit level stream with no notion of what a level means, so Step 4b reuses them for repetition levels and pairs them with bulk level-to-offset reconstruction in `src/column/levels.rs`, without replacing the per-leaf ancestor-threshold validity model.
- **PLAIN fixed-width.** A copy. For a nullable column, dense values are spread into their rows by the validity bits (`src/primitives/spread.rs`): a branch-free 8-row table for a constant width, and one copy per run of valid rows for any other.
- **PLAIN booleans.** The page's bits are already the output's bit order, so required rows are a shifted bit copy (`src/primitives/bitmap.rs`) from the page's bit to the batch's bit, which may differ. For a nullable column the dense bits are deposited over the valid rows (`spread_bits`), 56 rows at a time through a byte table indexed by each validity byte and the bits it takes; with no branch on the bits, its cost does not follow the count of valid rows, as a loop per valid row's did, and the levels, not the deposit, now bound a nullable read. Compressed boolean pages are not decompressed into the output: that would need the batch to start on a byte, and the copy it saves is an eighth of the scratch.
- **`BYTE_STREAM_SPLIT` (Step 3b).** A page of `N` values of `W` bytes is `W` streams of `N` bytes, stream `j` holding byte `j` of every value; there is no header (`src/encoding/byte_stream_split.rs`). The values take the bytes PLAIN ones do, so a page shares size checks and skips, and only the decode differs. Widths 2, 4, and 8 are one loop over `[[u8; W]]` with a byte store a stream, which LLVM turns into interleaving stores; width 16 is decoded in two stages, its 4-byte words a block at a time, then the words interleaved; any other width takes a run-time width a block of values at a time. Rows with nulls are decoded a block at a time onto the stack and spread, or, at a width with no constant kernel, each run of valid rows straight from the streams. Split decimals are decoded onto the stack a block at a time and converted.
- **`DELTA_BINARY_PACKED` (Step 3b).** A header (block size, miniblocks a block, value count, first value), then blocks of a minimum delta, a bit width a miniblock, and the miniblocks' deltas bit-packed as the hybrid packs them (`src/encoding/delta_binary_packed.rs`). `DeltaDecoder` keeps positions, counts, and the last value, so a read may stop anywhere: whole groups are unpacked a run at a time onto the stack (one width dispatch a run, up to 64 bits for `INT64`) and summed into the output in the values' own width, wrapping; a miniblock of bit width 0 is a constant delta, filled without unpacking and passed over in one step; a skip sums deltas without writing values. The stream's value count is held to the page's levels when the page is prepared (all of its rows, none, or no more than its rows) and exactly at its last row, where the stream must also end with the section. Rows with nulls go through the single canonical block-and-spread driver (`decode_nullable_fixed_blocks` in `src/column/layout/blocks.rs`) shared with `ALP` and conversions.
- **`RLE` booleans (Step 3b).** A 4-byte length, then a hybrid stream of bit width 1, decoded by the same 1-bit decoder as definition levels (`BitRleDecoder::decode_bits` in `src/encoding/rle/bit.rs`, adapted by `RleBooleanCursor` in `src/column/page/values/rle_boolean.rs`): a bit-packed group is copied into the values bitmap with a shift, a repeated run is a fill. Required rows go straight into the bitmap at the batch's bit; rows with nulls are decoded a block of dense bits at a time onto the stack through `decode_nullable_bit_blocks` (`src/column/layout/blocks.rs`) and deposited over the valid rows with `spread_bits`, as PLAIN booleans are. A page of nothing but nulls may store no values or an empty stream. The length must be the rest of the values section, and at the page's last row the run holding its last value must end the stream: values left in that run are accepted (a bit-packed run is padded to a group of 8 by every writer, and a repeated run longer than needed is accepted alike), bytes after it are not.
- **Deprecated `BIT_PACKED` levels (Steps 3b, 4a).** A V1 page of a nullable or optional-struct column may give its definition levels in the deprecated `BIT_PACKED` encoding: `ceil(entries * bit_width / 8)` bytes (`frame_v1_body` with `LevelsEncoding::BitPacked` in `src/page/body.rs`) with no length prefix, packed from the most significant bit of each byte down, as the format and parquet-java's packer have it. No current writer emits them. For every width `1..=8`, `BitPackedMsb` unpacks MSB-first `bit_width`-bit values directly from the level slice without copying uncompressed pages into scratch, with the same `<= max_level` validation and ancestor-threshold emission. A flat page's 1-bit levels are classified as exactly as hybrid ones: their valid entries are counted (padding bits aside), so a page of one kind is all-valid or all-null and its values are held to that, and only a mixed page is decoded entry by entry. A required column's page has no level bytes, whatever encoding its header names (old parquet-mr files say `BIT_PACKED`). arrow-rs reads these levels least significant bit first, against the format; the fuzz target does not compare such pages.
- **PLAIN byte arrays.** Raw PLAIN slicing/skipping lives in `src/encoding/plain.rs`; Arrow 32-bit offsets, contiguous string decoding, nullable offset spreading, and UTF-8 validation live in `src/column/layout/byte_array.rs`, using 32-byte fixed-block copies for short strings, an 8-wide constant-length guess-and-verify fast path, nullable offset spreading through the same 256-entry table that spreads fixed-width values, and ASCII-fast-pathed `simdutf8` + continuation-byte boundary validation; see "Short strings" below for the measured verdicts.
- **`DELTA_LENGTH_BYTE_ARRAY` (Step 3c).** One `INT32` `DELTA_BINARY_PACKED` stream of value lengths followed by all string bytes concatenated with no delimiters, decoded by `DeltaLengthByteArrayDecoder` (`src/encoding/delta_length_byte_array.rs`), a `Copy` stream decoder wrapped by `DeltaLengthCursor` in `src/column/page/values/delta.rs`. On page preparation, `DeltaDecoder::end_offset` steps over miniblock headers by declared bit widths (without unpacking deltas) to locate where the value bytes start. For byte arrays (`src/column/layout/byte_array.rs`), lengths are decoded 1,024 at a time straight into the caller's offsets, checked non-negative, and turned into offsets by an 8-lane tree prefix sum (`prefix_sum_offsets_in_place`), and the step's value bytes are copied in one `copy_from_slice`; UTF-8 validation, when asked for, is one `simdutf8` call and a check of each boundary, in the step driver every byte-array encoding shares (`decode_byte_array_slots`). When `output.values` runs out of room, the decoder goes back to the last whole row that fits and the step returns `Stopped::OutputFull { needed }`, `needed` the value bytes left in the page. Decimals (`src/column/layout/convert.rs`) and skips decode lengths in 512-entry stack blocks; decimals are converted straight from the section (`convert_decimal_at_128` or `convert_decimal_at_256`), and nullable ones through `src/column/layout/blocks.rs`. At the page's last row, the lengths stream and the value bytes must end together.
- **`DELTA_BYTE_ARRAY` (Step 3c).** Two back-to-back `INT32` `DELTA_BINARY_PACKED` streams—prefix lengths copied from the immediately preceding non-null value, then suffix lengths—followed by the concatenated suffix bytes, decoded by `DeltaByteArrayDecoder` (`src/encoding/delta_byte_array/`: pure stream decoder, skips, and checks in `mod.rs` plus fixed-width decoding in `fixed.rs`; Arrow byte-array and decimal adapters live in `src/column/layout/{byte_array,convert}.rs`, and the page state, `DeltaByteArrayState`, in `src/column/page/values/delta.rs`). Allowed for `BYTE_ARRAY` (strings/binary or decimals) and `FIXED_LEN_BYTE_ARRAY` (as stored or decimals). On page preparation, `DeltaDecoder::end_offset` locates both stream boundaries without unpacking deltas, and both streams' header value counts must agree with each other and with the page's non-null count. Every decoder call is handed the value before its first in a `Vec<u8>` the reader owns (`DeltaByteArrayState`), and leaves it holding its last, so values are rebuilt across batch boundaries, `OutputFull` pauses, and skips inside a page without borrowing page bytes; it grows only for a value longer than any before. Within a step, 512-value blocks of prefix and suffix lengths are decoded onto the stack; byte arrays copy each prefix from the value before it already in `output.values` with 32-byte fixed-block copies (`copy_prefix_within` + `copy_plain_value`), 16-byte `FIXED_LEN_BYTE_ARRAY` values are blended in a `u128` register once the block's `prefix + suffix == 16` check passes, and decimals are rebuilt in a 32-byte stack buffer and converted with one fixed-size load. A full values buffer asks for every value byte left in the page, prefixes included, which it finds by decoding the prefix lengths left. A skip checks each value front to back and then rebuilds only the last, back to front from the suffixes that hold its bytes.
- **`ALP` (Step 3d).** A 7-byte header (`compression_mode == 0`, `integer_encoding == 0`, `log_vector_size in 3..=15`, `num_elements >= 0`), a `u32` vector offset table, and contiguous self-describing vectors of up to `1 << log_vector_size` values (`AlpInfo`, `ForInfo`, LSB-first bit-packed unsigned deltas, `u16` exception positions, raw IEEE-754 exception values), decoded by `AlpDecoder` (`src/encoding/alp.rs`, `Copy`, `<= 56` bytes, parameterized by the internal `AlpFloat` trait; page cursor in `src/column/page/values/alp.rs`). Vectors are parsed and validated on demand (with branchless NEON `cmhi.8h` position bounds/sortedness checking), aligned 8-value groups unpack in 128-element L1-resident tiles followed by NEON reverse-FOR + `scvtf` + exact two-step IEEE-754 decimal scaling (eliding `* 1.0` when `factor == 0`), and exceptions overwrite raw IEEE-754 bytes without canonicalizing NaN payloads (with a sorted-position cursor for partial-vector reads). Multi-vector skips jump in O(1) via the offset table; nullable pages go through `decode_nullable_fixed_blocks` (`src/column/layout/blocks.rs`); all-null pages accept both 0-byte sections and 7-byte zero-element headers.
- **Dictionaries.** A dictionary page is a PLAIN page of required values (`src/column/layout/dictionary.rs`, with index RLE decoding from `src/encoding/rle/int.rs`), read through the same `ActivePage` as a data page: into the caller's buffers by `read_dictionary` when codes are wanted, and otherwise into reader-owned storage rounded up to a power of two, so `index & (capacity - 1)` is in range by construction and safe Rust drops the bounds check. Indices are still validated: not at all when the bit width alone proves them in range, otherwise once per block by their maximum. A dictionary is held in its output form, so a converted type's entries are converted once here; storage for them is allocated only once the stored bytes are at hand, since a converted entry can be many times its stored size.
- **One path per step.** `read` has one page loop for every value kind and encoding (`ColumnReader::read_pages` in `src/column/reader.rs`, backed by `BatchTarget` in `src/column/batch.rs` for buffer checks, per-step slicing, and commit), a page has one way of becoming ready (`PendingPage::prepare` in `src/column/page/prepare.rs`, delegating V1/V2 CRC, framing, and decompression to `src/page/body.rs`), levels become validity bits in one place (`PageLevels::decode` and `PageLevels::fill_all_valid` in `src/column/levels.rs`, filling the leaf and ancestor bitmaps of the step's `LevelsTarget`, with `PageLevels::rewind_step` owning `OutputFull` rollback), and a page's values are held to its section in one place, at its last entry (`ValuesState::check_page_end` in `src/column/page/values/mod.rs`). What differs between fixed-width values, bits, dictionary codes, and byte arrays is one `match` per decode step over `ValuesTarget`, and how a slot takes up the values buffer (bytes, a bit, or a varying size) is one internal fact `BatchTarget` branches on once per step: a bitmap is handed whole to every step, which finds its slots at a bit offset, as validity does. A nullable batch of byte arrays, PLAIN or dictionary, decodes its dense values first and then spreads their offsets over the null slots; when the values buffer fills, the same spread stops at the slot that did not fit.
- **Scalar code only.** Kernels are written as clean fixed-block loops and checked with `cargo xtask asm`. Explicit SIMD waits for a profile that asks for it.

## Short strings

A PLAIN page of byte arrays is a chain: each value's position is known only after the length before it has been read. Walked one value at a time, that costs a load and an add per value however the loop is written, which bounds short strings far below copy speed. Each design below was measured against the plain walk on the 64 MiB corpus (full results in [`docs/perf/column-read.md`](../perf/column-read.md)):

1. **Copy without a branch per value (KEPT).** A string of up to 32 bytes is copied as a fixed 32-byte block when 32 bytes remain on both sides, with an exact copy at the tail. It removed the `memmove` that took 88% of the time: -80.7% on `byte_array_short/read`.
2. **Guess the offsets, then verify them.**
   - **Constant length (KEPT).** When the first three values share a length in `1..=32`, 8 length prefixes are checked at once and 8 blocks copied (`decode_const_len_blocks`), falling back on any mismatch: -61.1% on `byte_array_const/read`, with no cost to variable-length strings.
   - **Scanning for `[len, 0, 0, 0]` prefixes (REJECTED).** +222% on `byte_array_short/read`. After the block copy, the plain walk is already at the L1 load-to-use floor, about 5.8 cycles a string.
3. **Dictionary entries in fixed slots (KEPT).** When every entry of a `BYTE_ARRAY` dictionary is at most 32 bytes (and there are at most 65,536), `DictionaryBuffer` also keeps each in a 32-byte slot, so a row is one slot copy with no `[start, len]` lookup: -28.6% on `byte_array_dict_short/read`, -19.4% on `byte_array_dict_nullable_half/read`.
4. **Decompress into the output and compact in place (REJECTED).** +0.2%, noise. Unlike fixed-width values, strings still need every prefix read and every byte moved, and the scratch is already in L2.
5. **Not doing the work.** Dictionary codes skip materialization (79 GiB/s on `byte_array_dict_short/read_codes`), and `DELTA_LENGTH_BYTE_ARRAY` (Step 3c) stores lengths apart from bytes, so a page is bulk length decoding + one tree prefix sum + one `memcpy`: measured at 11.7 GiB/s on short strings (vs. 6.4 GiB/s PLAIN) and 51.0 GiB/s on long strings (near the 68 GiB/s `memcpy` floor). Parkay's writer should prefer it for strings it does not dictionary-encode.

Views into page bytes would avoid the copy too, and stay deferred as decided.

## Tests and oracles

- **Integration tests** are in `tests/integration/columns/`: fixtures written by arrow-rs, compared value for value with what was written and with arrow-rs's reader. Each Step 3a type has its own file (`boolean.rs`, `fixed_len_byte_array.rs`, `int96.rs`, `decimal.rs`) covering required and nullable chunks, V1 and V2 pages, PLAIN, dictionary (materialized and as codes), and fallback to PLAIN where the type has a dictionary, skips, reads from short input, undersized outputs, the encodings and columns turned away, and the output wrapped as an Arrow array (`Boolean`, `FixedSizeBinary`, `Timestamp`, `Decimal128`/`Decimal256`) without a copy. Converted types are compared with arrow-rs's own conversion: its `INT96` nanoseconds, out-of-range dates wrapping as they do there, and its decimal sign extension. Each Step 3b encoding is covered alike: `byte_stream_split.rs` and `delta_binary_packed.rs` for every type that allows them (logical types and decimals too), and `boolean.rs` for `RLE` values beside PLAIN ones (V1 and V2, runs and random bits, every bit offset, ten-row pages read in odd batches); each also turns its encoding away in the types that do not allow it and reads parquet-testing's files of it against arrow-rs (the split files, the delta files against their CSVs, and `rle_boolean_encoding.parquet`, whose V2 pages store repetition-level bytes). Step 3c adds `delta_length_byte_array.rs` and `delta_byte_array.rs` covering `BYTE_ARRAY` (required and nullable, V1 and V2, codecs, UTF-8 validation, `OutputFull` pauses and resumes, skips, empty strings, Arrow handoff), `FIXED_LEN_BYTE_ARRAY` (widths 2, 12, 16, 32, required and nullable), decimals (`Decimal128` and `Decimal256`), `EncodingNotAllowed` rejections, and parquet-testing's `delta_length_byte_array.parquet`, `delta_byte_array.parquet`, and all 17 columns of `delta_encoding_{required,optional}_column.parquet` against both CSV and arrow-rs. Step 4a adds `nested_structs.rs` covering multi-depth optional structs (`def_max` 2, 3, and deeper) against arrow-rs at every ancestor threshold, repeated reads appending into the same ancestor bitmaps, every physical type and encoding inside optional structs, all-valid and all-null pages (`level < max_level`), mid-page `OutputFull` rollback keeping exact ancestor bitmaps and null counts, skips and short inputs, error validation (`InvalidAncestorThreshold`, `AncestorValidityTooSmall`, `LevelsInvalid`), zero-copy Arrow `StructArray` handoff with sibling leaves, parquet-testing's `nested_structs.rust.parquet`, and a sweep over every optional-struct column in `testdata/parquet-testing/data/`.
- **Byte arrays of every encoding alike.** The integration tests of byte arrays (`tests/integration/columns/byte_array.rs`) and decimals (`decimal.rs`) run over PLAIN, `DELTA_LENGTH_BYTE_ARRAY`, and `DELTA_BYTE_ARRAY` pages; each delta encoding's file keeps only what is its own: prefix-sharing values, parquet-testing's files, a fallback from dictionary pages, and the types that do not allow it.
- **Hand-built pages** (`tests/integration/raw_pages/`) exercise the public API on synthetic single-chunk Parquet files for what no writer emits: every error path of page framing, length prefixes, stream headers, and stream ends (`framing.rs`, `delta_length_byte_array.rs`, `delta_byte_array.rs`, `alp.rs`, `byte_stream_split.rs`, `delta_binary_packed.rs`, `boolean.rs`, `rle_boolean.rs`), `BIT_PACKED` levels (`bit_packed_levels.rs`: 1-bit and multi-bit MSB-first, mixed, all valid, all null, out-of-range level validation, row counts that are not multiples of 8, stored and compressed, over PLAIN, dictionary, and bit values), and V2 repetition-level bytes that do not fit.
- **Generated streams.** Test-only generators pick a random list of runs and serialize it, producing legal streams arrow-rs never writes (runs of length 1, padded final groups, every bit width). These are not encoders and make no encoding choices. Real encode kernels are built with the writer and get their own benchmarking and profiling.
- **Fuzzing.** Targets for the page header and for column reads compared with arrow-rs (`column_read_arrow_diff`, every physical type, converted ones against arrow-rs's conversion, plus optional-struct leaves and ancestor validity bitmaps across nesting depths). `examples/fuzz_corpus.rs` seeds it with parquet-testing's small files and with small written files of each Step 3a type in several layouts (required and nullable, V1 and V2, codecs, PLAIN, dictionary, and fallback), a required V1 and a nullable V2 chunk of each Step 3b encoding for the types that allow it, required V1 and nullable V2 chunks of `DELTA_LENGTH_BYTE_ARRAY` (`BYTE_ARRAY`, decimals) and `DELTA_BYTE_ARRAY` (`BYTE_ARRAY`, `FIXED_LEN_BYTE_ARRAY`, decimals), required V1 and nullable V2 chunks of `ALP` (`FLOAT` and `DOUBLE` with decimals and IEEE-754 exceptions), and optional-struct files at depths 2 and 3 (V1 and V2, PLAIN, dictionary, byte array, boolean). Each chunk read whole is read again after a skip into it, which must give the same rows (and ancestor validity) from there on: the skips inside a page that pass over values without writing them. A nullable chunk with `BIT_PACKED` levels is not compared, since arrow-rs reads them in the other bit order.
- **Benchmarks** (`benches/column.rs`, fixtures in `bench-support/src/columns.rs`) touch every output byte, report decoded bytes per second, and compare against arrow-rs and the floors in the cost sketch. A fixture is added with each piece of the reader.

## Where Step 4b lands

Each thing repeated data needs lands in one named place, and
nothing below `column/` changes except level framing:

| 4b needs | Lands in |
|---|---|
| A maximum repetition level per chunk | `ChunkPlan` |
| How a page's repetition levels are stored | `PendingPage`, beside `definition_levels`, set in `parse_page_header` |
| Repetition-level bytes in a page | `PageLayout` and `page/body.rs` framing. A V2 page's are framed already, and passed over. `PageLayout` is three `u32`s and `ActivePage` 184 bytes; growing the page to 208 bytes for a repetition section and decoder measured as noise on `int32_small_pages` ("Decision 4" below). |
| Entries and slots that differ | Every place that now reads a step's entry count off its slot count, each commented so: `ActivePage::read` (and its direct-decompress exit), `ReadyPage::decode_step` (the levels decoded, and the `rewind_step` range of dropped entries), `PageLevels::rewind_step` (which subtracts nulls by entry from the step's bit offset), and `read_pages` (a step's slot count from the page's entries left) |
| Offsets and validity per nesting depth, each with its own length | `LevelsTarget` and `levels.rs` for the writes; `BatchTarget::reserve` and `BatchTarget::step` for checking and slicing the caller's per-depth buffers |
| Buffers that fill at an unknown row; rows that span pages | `batch.rs` and `read_pages` |
| Skipping rows by reading repetition levels | `ColumnReader::skip` and `PageLevels::skip` |
| Values under lists | Nothing: `page/values/` and `layout/` still take slots and a mask |

## Repeated data (Step 4b): design

> **Status: approved 2026-12-07, being built.** All four decisions were settled by the user that day.

### Terms

- **Entry.** One (repetition level, definition level) pair of a page. A page header's `num_values` and a chunk's `value_count` count entries.
- **Row.** A top-level record. It begins at an entry whose repetition level is 0 and takes every entry up to the next such entry.
- **Depth.** How many repeated nodes are on the path from the root to a schema node, the node included: `Node::repetition_level_max()`. Depth 0 is the rows; the leaf's depth is `R`, the chunk's maximum repetition level.
- **Slot.** One position of an array at some depth. Depth 0 has a slot a row. A leaf's values and validity have a slot per leaf slot (depth `R`).
- **`D_j`.** The definition level of the `j`-th repeated node on the leaf's path (its `Node::definition_level_max()`), with `D_0 = 0`.

One rule gives every array's length, and everything below follows from it:

> An entry opens a slot at depth `j` when its repetition level is `<= j` and its definition level is `>= D_j`.

A column without repetition is the case `R = 0`: every entry opens a row, which is why entries, slots, and rows were equal until now.

### What the core writes

Arrow's layout for nested lists, as buffers per schema node, each with its own length:

| Buffer | Indexed by | Contents |
|---|---|---|
| Offsets of a repeated node at depth `k` | Slots of depth `k - 1`, plus one | 32-bit little-endian. Entry `i` is how many depth-`k` slots come before slot `i` of depth `k - 1`; the last is the count so far. |
| Validity of an optional group at depth `j`, threshold `T` | Slots of depth `j` | Bit set when the slot's entry has a definition level `>= T`. An optional list's own group is such a node, one depth above its repeated child: its bit tells a null list from an empty one. |
| Leaf values and leaf validity | Leaf slots (depth `R`) | As today. An empty or null list has no leaf slot. |

- **Per-leaf thresholds, no record assembly.** Every buffer is a function of one leaf's two level streams and two or three numbers of its node. Sibling leaves produce identical offsets and validity for a shared ancestor, so a caller nominates one leaf per ancestor, as it does for optional structs today.
- **The core does not read list annotations (confirmed).** A repeated node gets offsets whatever is around it: a three-level `LIST`, a two-level legacy list (`repeated int32 element` under the group), a bare `repeated` field with no group, a legacy `array` or `_tuple` wrapper, a `MAP` or `MAP_KEY_VALUE`. These differ only in which schema node Arrow calls the element and whether a wrapper struct exists, which is a reading of the schema, not of the levels. That reading is the Arrow layer's (Step 6). The one fact the levels do carry, null against empty, is the validity of the optional group above the repeated node, and a bare repeated field simply has no such group. I looked for a legacy layout that needs a different level rule and found none.

### Public API

```rust
// A repeated column is no longer turned away. `Unsupported::Nested` goes.
let chunk = Chunk::new(schema.column(index)?, facts.location(slot)?)?;
chunk.repetition_level_max();   // new: 0 for a column without repetition

// One type for every buffer an ancestor has. Replaces `AncestorValidity`.
let mut ancestors = [
    AncestorOutput::validity(list_group, &mut list_validity),   // an optional group
    AncestorOutput::offsets(repeated_node, &mut list_offsets),  // a repeated node
];
let mut output = ColumnOutput::new(&mut values)
    .with_validity(&mut leaf_validity)
    .with_ancestors(&mut ancestors);

// Same signature. `row_count` counts whole rows.
let progress = reader.read(bytes, &mut codecs, &mut output, row_count)?;

// New parameter: `codecs`.
let progress = reader.skip(bytes, &mut codecs, row_count)?;
```

- **`AncestorOutput<'a>`** replaces `AncestorValidity<'a>`. Both constructors take the ancestor's `Node` and read its levels themselves, so a caller cannot pass a threshold that belongs to another node. `validity(node, bitmap)` is for an optional group at any depth; `offsets(node, offsets)` is for a repeated node, which may be the leaf itself. Accessors: `slot_count()` (slots written to this buffer) and `null_count()`. An offsets buffer holds `slot_count() + 1` offsets.
- **`ColumnOutput`** gains `slot_count()`, the leaf slots written: the length of the values, the leaf validity, and a string leaf's offsets. `row_count()` stays the whole rows written. For a column without repetition the two are equal.
- **`Progress::row_count()`** is the rows the call completed. `null_count()` is the null leaf slots it wrote.
- **`Stopped::OutputFull { buffer, needed }`** gains `buffer`, naming which buffer ran out: `OutputBuffer::{Values, Offsets, Validity, Ancestor { index }}`. `needed` is the room that buffer needs for the rest of the page, an upper bound: for string bytes what it is today, and for a slot-indexed buffer the page's entries left times a slot's size, since an entry opens at most one slot at any depth.
- **Buffer sizing.** A buffer indexed by rows (every buffer of a column without repetition, and depth-0 ancestors of a repeated one) is checked before anything is read, and a short one is the error it is today. A buffer indexed by slots under a list fills at a row nobody can know ahead, so it is never an error: the read stops with `OutputFull`.
- **Nothing else changes.** `read_dictionary`, dictionary codes, `ReadOptions`, `ChunkBytes`, and `ValuesLayout` are as they are. A 4a caller changes `AncestorValidity::new(threshold, bitmap)` to `AncestorOutput::validity(node, bitmap)`.

### Decision 1: a buffer fills partway through a row

*Decided 2026-12-07: do what other Parquet readers do. A read may stop with a row open, and that is the only path.*

- **What happens.** When a slot-indexed buffer or the string bytes fill, the read stops with `OutputFull` at the entry that did not fit. Everything written stays, including the open row's slots. `row_count` reports whole rows only. The caller grows the named buffer and calls again with the same output; the reader carries one fact across calls, that a row is open. The same state serves `MissingBytes` in the middle of a row, and a row that runs over a page boundary.
- **Why this and not a rewind to the row's start.** A rewind cannot be the only path: a row may have begun in an earlier page whose decompressed bytes the scratch no longer holds, and one row may be larger than any buffer. So stop-and-grow must exist, and once it does a rewind is a second way to end a read, with a saved decoder state per row start to maintain.
- **What it costs a caller who wants to flush instead of grow.**
  - *It cannot flush in the middle of a row.* It flushes at the row boundaries a read returns at, so it picks its own high-water mark: read in modest row counts, flush once the buffers pass the mark, and grow only when one call's rows overflow the slack. Its batch memory is bounded by the mark plus one row, not by a fixed size.
  - *The 32-bit offset limit inside an open row is an error, not a flush.* Today a flat string batch that reaches `i32::MAX` bytes stops and the caller flushes. With a row open there is nothing consistent to flush, so that becomes `ReadError::OffsetsBeyondLimit`. A caller stays clear of it by flushing well before 2 GiB. This is a ceiling, to be marked in the code.
  - *Upgrade path if a consumer needs exact flush-on-full:* a helper that moves an open row's partial slots (values, shifted validity bits, rebased offsets) into a fresh output. It is about 100 lines over existing primitives and changes nothing else, so it is left until a consumer asks.
- **This is what other readers do** (the user's rule for this decision, 2026-12-07). arrow-rs 60.2.0 reads whole records only into buffers it grows, reads a row on into the next page, has no flush inside a row, and returns an error when 32-bit offsets overflow. Parquet C++'s `RecordReader` grows its buffers the same way. Parkay differs only in who grows the buffer: the caller, after `OutputFull`.
- **Columns without repetition keep today's behaviour**: the entry that did not fit is taken back, and no row is ever open.

### Decision 2: skipping rows of a repeated column

*Decided 2026-12-07: `skip(bytes, &mut codecs, row_count)`, one signature for every column. arrow-rs's `skip_records` does the same work: a page's row count where its header has one, and repetition levels otherwise.*

- **Why the signature must change.** In a V1 page the row boundaries are in the repetition levels, which are inside the compressed body. Skipping rows there means fetching, checksumming, and decompressing the page, then walking its repetition levels. Definition levels and values are still not decoded: they catch up lazily, as today, and never if the rest of the page is skipped too.
- **What stays header-only.** Every column without repetition, exactly as now: `codecs` is passed and not touched. A V2 page skipped whole, by its header's `num_rows`. A V2 page skipped in part reads its repetition levels where they are stored, uncompressed.
- **Rejected: deferring the work to the next `read`.** `skip` would return a row count it has not established, and could not report the chunk's end.
- **Rejected: a second skip method for repeated columns.** Two ways to do one thing.
- **A row that a skip leaves open.** If the last skipped row ends exactly at a V1 page's end, only the next page's first level says whether it continues. `skip` does not fetch that page to find out. It returns, and the reader remembers that an open row is being skipped; the next `read` or `skip` passes over its continuation first. So the reader's cross-call state is three-valued: no row open, a row open and being read, a row open and being skipped.
- **Consequences to state in the docs.** For repeated V1 pages a skip can return `MissingBytes` for a page body, and reports a malformed or corrupt page itself.

### Decision 3: the public output

*Decided 2026-12-07: replace `AncestorValidity` with `AncestorOutput`, as in "Public API" above.*

- **One read method, one attachment point.** Offsets and validity are both "a buffer an ancestor owns, with its own length", so they are one type and travel on `ColumnOutput::with_ancestors`, as ancestor validity does now.
- **Constructors take a `Node`.** An ancestor's buffer needs three levels (its depth, the definition level that opens a slot at that depth, and its own threshold). Three interchangeable `u8` parameters would be a trap; the node carries all three, and `column/` already consumes `metadata`'s public API.
- **What the reader cannot check** is that the node really is an ancestor of the leaf: `Chunk` does not keep the path. A wrong node gives wrong but in-bounds output, as a wrong threshold does today. Its levels are checked against the chunk's ranges (`ReadError::InvalidAncestor { index, .. }`, replacing `InvalidAncestorThreshold`).
- **Rejected: extending `AncestorValidity` with an optional offsets buffer.** A repeated node has offsets and no validity; an optional group has validity and no offsets. One struct with two optional halves would always be half empty.

### Decision 4: repetition levels in `PageLayout`

*Measured and decided 2026-12-07: put both in the page. `PageLayout` gains the repetition section and `ReadyPage` a repetition-level decoder; `ActivePage` grows from 184 to 208 bytes and its size assertion moves with it.*

`ActivePage` is 184 bytes today (`PendingPage` 64, `ReadyPage` 104 with 3 bytes spare). A repeated page needs two things a flat one does not: where its repetition levels are, and a decoder for them.

- A V1 page's repetition levels do not end where its definition levels start (the definition levels' 4-byte length sits between), so the section is two more offsets: `PageLayout` goes from 12 to 20 bytes and `ActivePage` to 192.
- A repetition-level decoder beside the definition-level one is 16 bytes more: 208.

**The measurement.** The full growth to 208 bytes was modelled with fields that every page start writes (two `u32`s in `PageLayout`, a second `PageLevels` in `ReadyPage`), with no feature code, and run against the tree before it (`step4b-base`, `d5eef7063d`): 6 paired rounds, scan drift up to 0.8%. Copied from `cargo xtask report step4b_page208.a step4b_page208.b`:

| Benchmark | 184 bytes (`step4b-base`) | 208 bytes | Change | Verdict |
|---|---|---|---|---|
| `column_int32_small_pages/read` | 1.919 ms ± 1.4% 32.57 GiB/s | 1.926 ms ± 2.0% 32.45 GiB/s | +0.3% | `~` |
| `column_int32_small_pages/read_wide` | 2.209 ms ± 1.7% 28.29 GiB/s | 2.192 ms ± 2.0% 28.52 GiB/s | -0.4% | `~` |
| `column_int32_small_pages/skip` | 513.38 µs ± 0.9% 121.74 GiB/s | 516.55 µs ± 0.5% 120.99 GiB/s | +0.6% | `~` |
| `column_int32/read` | 1.068 ms ± 2.0% 58.53 GiB/s | 1.056 ms ± 2.0% 59.17 GiB/s | +0.0% | `~` |
| `column_int32/skip` | 28.80 µs ± 1.4% 2169.91 GiB/s | 28.94 µs ± 0.9% 2159.35 GiB/s | +0.5% | `~` |
| `column_bool/read` | 673.54 µs ± 1.3% 11.60 GiB/s | 675.99 µs ± 0.9% 11.56 GiB/s | +0.1% | `~` |
| `column_int32_nullable_half/read` | 3.476 ms ± 2.0% 17.98 GiB/s | 3.439 ms ± 3.3% 18.17 GiB/s | -0.8% | `~` |
| `column_int32_nullable_half/skip` | 27.70 µs ± 1.0% 2256.56 GiB/s | 27.95 µs ± 0.5% 2236.51 GiB/s | +0.7% | `~` |

All 11 measured workloads were noise (0 faster, 0 slower), `int32_small_pages` included, so 24 more bytes a page start cost nothing that can be measured.

- **Why the simple form.** A page's layout describes itself, and its repetition decoder sits beside its definition decoder, where the step that walks both finds them.
- **Rejected, since the growth is free:** keeping `ActivePage` at 184 by moving the repetition decoder into the reader's storage (as `DeltaByteArrayState` was) and deriving the repetition section from the definition levels' start and the two length-prefix sizes. It would put a decoder apart from the page it belongs to and make the layout depend on the page's encodings.
- **What the model does not show** is what the real decoder costs on a repeated page; that is measured with the feature, on the new list entries.

### Levels to offsets, in bulk

A step never looks at one entry at a time. It walks both level streams in blocks of up to 64 entries and turns each block into 64-bit masks, one bit an entry.

1. **A block answers one question.** Each stream hands the next `n <= 64` levels as a `LevelBlock`, which answers `ge_mask(t)`: the entries whose level is `>= t`. A repeated run answers with all ones or zero. Unpacked bytes answer through `bytes_ge_mask_64`, the SWAR compare 4a added. The forms 4a already has for definition levels (one-bit streams as bits, two-bit streams as bit-planes) answer in one bitwise operation, and are added for repetition levels only where a profile asks. The decoders gain a pull form of the walk they have (the current run if it repeats, or the next `n` symbols into a byte block); they still know nothing of what a level means.
2. **Slot masks.** For each depth `j` that a buffer needs: `starts_j = !repetition.ge_mask(j + 1)` and `slots_j = starts_j & definition.ge_mask(D_j)`. `starts_0` is the row starts; `slots_R` is the leaf slots, where `starts_R` is all ones.
3. **Validity** of a node at depth `j` with threshold `T`: the bits of `definition.ge_mask(T)` at the positions set in `slots_j`, packed together and appended (`popcount(slots_j)` bits). When `slots_j` is all ones, which is every block with no empty or null list, the mask is appended as it is.
4. **Offsets** of a repeated node at depth `k`: for each set bit `p` of `slots_{k-1}`, append `base + popcount(slots_k & below(p))`, then add `popcount(slots_k)` to `base`. That is one store a list, not a value, and nothing at all for a block inside one long list. The offset after the last slot is `base`, written when the step ends.
5. **The leaf.** Its validity is item 3 at depth `R` with the chunk's maximum definition level. The values then decode exactly as now, into `popcount(slots_R)` slots under that validity mask: `page/values/` and `layout/` do not change.
6. **Where a step ends.** Three limits, all applied to the block's masks: the rows the call still owes (cut before the row start after the last owed row, a select on `starts_0`), the page's entries, and each slot-indexed buffer's room (cut before the entry whose slot does not fit, a select on that buffer's slot mask). A cut happens at most once a call. The decoders are then put back to the block's start, a 12-byte copy each, and moved forward to the cut.
7. **Taking a step back.** When string bytes run out after the levels were decoded, each output's counts are restored to the step's start and the levels are decoded again up to the leaf slot that fit. This replaces today's `rewind_step`, which counts nulls back out of the bitmaps, for flat columns too: one way to take a step back.

- **Per-block cost** is a few word operations per attached buffer, whatever the nesting. Nothing is sized by `R`: the reader holds `R` and `D_R`, and each attached buffer brings its own levels.
- **Runs.** When both streams are inside repeated runs, a stretch of any length is one constant (repetition, definition) pair: every buffer takes a fill, an arithmetic sequence, or nothing. This is how a page of null lists, or one long list of valid values, is stored. It is the first optimization candidate, built only if the profile of the fixtures below shows the block path far from its floor.
- **Where it lands.** The repeated walk is one more arm of `PageLevels::decode`, beside the flat and nested arms, which are not touched. The page loop, the step, page preparation, and the values are the ones every column uses. The one structural change to shared code is that a step's values are narrowed to its slots after its levels are decoded, not before, since for a repeated column the levels are what say how many slots there are.

### Rows across pages

- **A row closes** when the next entry has repetition level 0, when the chunk's entries end, or when the next page is V2 (which must start a row). Until one of those, a read that owes that row keeps going into the next page.
- **`read` resolves; `skip` defers** (Decision 2).
- **No row count is needed from the page.** A V1 header has none. A V2 header's `num_rows` is used only to skip the page whole.
- **Offset index.** Step 4b does not read it. A caller that has one (Step 5a) can seek to a page that starts a row; the reader handles the general case without it.

### Error cases

| Case | Result |
|---|---|
| A repetition or definition level above its maximum | `ReadError::Rle` (`RleError::ValueOutOfRange`), as now |
| A malformed or truncated repetition-level stream | `ReadError::Rle` |
| A V1 page whose repetition-level length runs past its body | `ReadError::Page` (`PageError::LevelsTruncated`) |
| A repetition-level encoding other than `RLE` or `BIT_PACKED` | `ReadError::Unsupported` |
| The chunk's first entry, or a V2 page's first entry, has a repetition level above 0 | `ReadError::LevelsInvalid` |
| A V2 header with more rows than values | `ReadError::LevelsInvalid` |
| An `AncestorOutput` whose levels are outside the chunk's | `ReadError::InvalidAncestor { index, .. }`, before anything is read |
| A row-indexed ancestor buffer too small for the rows asked for | `ReadError::AncestorTooSmall { index, needed, found }`, before anything is read |
| 32-bit offsets run out inside an open row | `ReadError::OffsetsBeyondLimit` (Decision 1) |
| A slot-indexed buffer fills | Not an error: `Stopped::OutputFull` |
| The chunk ends inside a row | Not an error: the row is complete |

- **Deprecated `BIT_PACKED` repetition levels** in V1 pages are read, through the `BitPackedMsb` that reads such definition levels. No current writer emits them.
- **Accepted, not checked (decided 2026-12-07, as arrow-rs does): level sequences no writer produces that still give valid arrays.** An entry that continues a list (repetition level `r > 0`) while its definition level says the list is absent gets no slot at that depth, and an element that follows a null list is counted into the list before it. The output is in bounds and its offsets are monotonic, and arrow-rs reads such pages without complaint. Rejecting them would need a carried bit a depth across blocks. A `// Note:` will mark it.

### Cost sketch

Per entry, a repeated column stores a repetition level beside its definition level, 1 to 3 bits each for ordinary schemas, and the reader must look at both to find a row.

| Stage | Expected cost | Why |
|---|---|---|
| Decoding the second level stream | About what the definition levels cost today | The same decoders, a second time. |
| Masks, a block | A few word operations per attached buffer per 64 entries | Compares on bytes or bit-planes, ANDs, popcounts. |
| Validity under a list | Near the 4a rate where lists are rarely empty; a pack per block where they often are | The pack is skipped when every entry of a block has a slot. |
| Offsets | One 4-byte store a list | Short lists are bound by it; long lists pay almost nothing. |
| Values | Unchanged | Same slots and mask as a nullable column's. |
| Ending a step | Constant, once a call | Two selects and a short re-walk of one block. |
| Skip, V1 | Decompression plus the repetition levels | Definition levels and values are not decoded. |
| Skip, V2 whole page | A header | `num_rows`. |
| Flat and optional-struct columns | Unchanged | One predictable branch a step on `R > 0`, and a values slice narrowed after the levels. Both are on the regression run. |

Floors and references to measure against:

- **`memcpy` of the output**: values, offsets, and validity bytes together.
- **The flat twin**: the same leaf values with the same definition-level pattern in a column without repetition, read by today's reader. The gap between a list read and its twin is what repetition costs, and it is the number to drive down.
- **arrow-rs, least work**: its column reader filling raw level and value buffers, building no offsets. Parkay builds offsets and validity and should still be faster.
- **arrow-rs, like for like**: its list array reader.

Expectations, as relations: long lists and null-run lists near their flat twin; short lists (a few elements) within a small factor of it, with the factor explained by a profile; ahead of both arrow-rs references on every entry.

### Test plan

- **arrow-rs written fixtures** (`tests/integration/columns/lists.rs`, `maps.rs`): required and optional lists of required and optional elements; lists of every physical type and encoding through the existing matrix; lists of strings; lists of lists; lists of structs and structs of lists; maps. V1 and V2 pages, codecs, small pages. Each is compared with arrow-rs's arrays buffer by buffer, read in odd batch sizes, with slot buffers deliberately too small so that reads stop and continue mid-row at every depth, with skips, and from short input. The buffers are wrapped as Arrow `ListArray` and `MapArray` without a copy.
- **parquet-testing**: `list_columns`, `nested_lists.snappy`, `nested_maps.snappy`, `null_list`, `old_list_structure`, `repeated_no_annotation`, `repeated_primitive_no_list`, `map_no_value`, `incorrect_map_schema`, `large_string_map.brotli`, `nullable.impala`, `nonnullable.impala`, and a sweep over every repeated column in `data/`. The legacy files are where "the core ignores annotations" is tested: offsets per repeated node, compared with what arrow-rs's reading of the same schema yields.
- **Hand-built raw pages** (`tests/integration/raw_pages/repetition.rs`), for what no current writer emits. arrow-rs ends pages on row boundaries, so every row that spans pages is hand-built: a row over two and three V1 pages; a row larger than a page; a page that is all continuation; a chunk that ends inside a row; a skip that ends at a page boundary with the row continuing, then a read and then a skip; `MissingBytes` mid-row; each buffer kind filling mid-row; string bytes filling mid-row; `BIT_PACKED` repetition levels; and every row of the error table.
- **Unit and property tests**: the block walk against a per-entry reference over random levels, attached buffers, row budgets, and buffer sizes; the new bit primitives; each `LevelBlock` form's `ge_mask`.

### Fuzz plan

`column_read_arrow_diff` stops turning repeated leaves away.

- **Oracle.** arrow-rs's column reader gives the raw (repetition, definition, value) triples. A per-entry reference in the harness applies the slot rule to them and builds every ancestor's offsets and validity. It shares no code with the bulk walk.
- **What is compared.** Leaf values and validity, and every optional and repeated ancestor's buffer, across random batch sizes, with slot buffers that start too small and grow on `OutputFull`. Each chunk is read again after a skip of rows into it, which must give the same rows from there on.
- **Not compared.** Pages with `BIT_PACKED` repetition levels, which arrow-rs reads in the other bit order, as for definition levels. A first repetition level above 0 must be an error from Parkay.
- **Seeds.** `examples/fuzz_corpus.rs` adds small written list, map, and nested-list files (V1 and V2, PLAIN and dictionary, strings) and parquet-testing's nested files.

### Benchmark entries

Each decodes 64 MiB of leaf values, as the corpus does.

| Entry | Shape | Shows |
|---|---|---|
| `list_int32_short` | Optional list of optional `INT32`, 0 to 7 elements, some null lists and elements | Offsets and packed validity, the common case |
| `list_int32_long` | Lists of hundreds of elements, no nulls | Runs: should sit near its flat twin |
| `list_int32_null_runs` | Mostly null and empty lists, in long runs | Constant stretches |
| `list_byte_array_short` | Optional list of strings | Strings under a list, `OutputFull` mid-row |
| `list_list_int32` | Two levels of lists | `R = 2`, two offsets buffers |
| `map_byte_array_int32` | A map, key leaf and value leaf read apart | Sibling leaves, offsets from the nominated one |
| `list_int32_short_v2_lz4_raw` | The first entry as compressed V2 pages | Header-only skips |

- **Workloads**: `read` (leaf and every ancestor buffer), `read_values` (leaf only, no ancestors: what rows alone cost), `skip` on `list_int32_short` (V1, through the levels) and its V2 twin (headers), and `read_sparse` on `list_int32_short`.
- **Flat twins** of `list_int32_short` and `list_int32_long`, as floors.
- **References**: both arrow-rs forms above, per entry.
- **Regression set**, run when an increment changes code they go through: `int32`, `int32_small_pages`, `bool`, the nullable and optional-struct entries, and `byte_array_nullable_half`.

### Size and increments

About 1,400 to 1,750 lines of production code: the walk and kernels in `levels.rs` are roughly a third, then `batch.rs`, `reader.rs`, `output.rs`, framing, and the decoders' pull form. That is at the top of the expected range and inside it. There is no second read path.

1. Shared plumbing with repeated columns still turned away: repetition-level framing, `AncestorOutput` in place of `AncestorValidity`, `skip` taking `codecs`, a step's values narrowed after its levels, one way to take a step back. No behaviour changes; regression run.
2. The block walk and its primitives in `levels.rs`, tested against the per-entry reference. Not yet reachable from `read`.
3. Reading repeated fixed-width leaves: slot-indexed buffers, rows across pages, the open row. Fixtures, references, first profile.
4. Strings, bits, and dictionary codes under lists, and string bytes filling mid-row.
5. Skips.
6. Optimization, by profile.
7. Once: the fuzz run, the full check, the full paired bench, the doc pass.

## Decided (2026-11-25, updated 2026-12-02)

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
- **Constant widths are kept only where measured** (4, 8, 16, and 2 for spreading; Step 3b added 2 and 16 for `BYTE_STREAM_SPLIT`; Step 3c added 16 for `DELTA_BYTE_ARRAY`, both its blend and its nullable rows' table), as "Decoding" says.

Settled by Step 3b (2026-12-01):

- **Which types an encoding allows is the format's, and a page's encoding is held to it in one place.** `parse_page_header` resolves every data page's encoding against what the chunk's values are read as (`ValuesDecode`), into what that page decodes to: a dictionary's entries or byte arrays, split values as stored or as decimals, `RLE` bits, or the Step 3c delta byte-array encodings. A page in an encoding its values do not allow is `ReadError::EncodingNotAllowed`, a malformed page rather than an unsupported one, so no decode step is ever handed an encoding and an output that do not go together, and none has an arm for it. The values alone settle every encoding but `DELTA_BINARY_PACKED` and `DELTA_BYTE_ARRAY`, since 4 stored bytes are an `INT32`, a `FLOAT`, or a `FIXED_LEN_BYTE_ARRAY(4)`: for these the chunk carries one fact from its type, which of the two it allows (`Chunk::delta_encodings`).
- **`BYTE_STREAM_SPLIT` keeps constant widths 2, 4, 8, and 16** (`[[u8; W]]`); every other width is read at a run-time width. Width 16 is decoded in two stages (words, then their interleaving); the same two stages at width 8 were measured slower and rejected.
- **A `DELTA_BINARY_PACKED` stream is held to its page.** Its value count must be the page's non-null values (checked as far as the levels' classification tells when the page is prepared, and exactly at its last row), and no bytes may follow the last miniblock it needs. A last miniblock cut short at the section's end is accepted once every value's bits are found in it, as arrow-rs and Arrow C++ accept it. Rejected: a block size of 0 (or not a multiple of 128 in miniblocks of a multiple of 32), a varint of more than 64 bits, a miniblock bit width above the values' width, a header count above the page's non-null count, and bytes left over. An `INT32` stream whose first value or a block's minimum delta is outside the 32-bit range is an error, as in arrow-rs.
- **An `RLE` boolean stream's length must be the rest of its values section**, which every writer gives; arrow-rs accepts a shorter one and ignores what follows, but no writer needs that. At the page's last row the run holding the last value must end the stream: its own leftover values are accepted (a bit-packed run is padded to a group of 8; a repeated run longer than needed is accepted alike, as arrow-rs does), and any byte after it is an error. A page of nothing but nulls may store no values (arrow-rs and parquet-java write an empty stream's 4-byte length).
- **`BIT_PACKED` levels are read most significant bit first**, as the format and parquet-java's packer have them; arrow-rs reads them least significant bit first and is not followed. Every width (`1..=8` bits) is unpacked MSB-first directly from the level slice by `BitPackedMsb` without copying uncompressed pages into scratch.
- **A nullable or optional-struct column's V2 page with repetition-level bytes is read**, passing over them once they and the definition levels fit the page, as arrow-rs does; one writer (parquet-testing's `rle_boolean_encoding.parquet`) stores an empty run there. A required column's V2 page must store no level bytes at all: that writer would store bytes of both kinds in one, no such file is known, and passing over them would put a levels size on the format every required page takes. A ceiling, noted in `parse_page_header`.

Settled by Step 3c (2026-12-01):

- **Stream boundaries are located without unpacking deltas.** `DeltaDecoder::end_offset` steps across miniblock bit widths to find where the concatenated payload (for `DELTA_LENGTH_BYTE_ARRAY`) or the suffix-lengths stream and payload (for `DELTA_BYTE_ARRAY`) begin, with no per-page allocation and no unpacking up front.
- **`DELTA_LENGTH_BYTE_ARRAY` decodes lengths straight into the offsets slice** in 1,024-value chunks, runs an 8-lane tree prefix sum (`prefix_sum_offsets_in_place`), and copies value bytes in one `copy_from_slice` (-8.1% to -25.4% over decoding into a temporary stack buffer; the tree sum alone is 8–15% of it on short strings). Negative lengths fail with `DeltaByteArrayError::NegativeLength`, values that end before their lengths with `DeltaByteArrayError::Truncated`, and value bytes left over at the page's end with `ReadError::ValuesSize`.
- **`DELTA_BYTE_ARRAY`'s decoder and previous value are the reader's** (`DeltaByteArrayState`), not the page's: the value's buffer is reused from page to page, so values are rebuilt across batch boundaries, `OutputFull` pauses, and skips inside a page without borrowing page bytes or allocating in steady state, and the decoder, twice a delta stream's, would grow every page the reader starts (`ActivePage` is 184 bytes, with `DELTA_LENGTH_BYTE_ARRAY`'s decoder the largest page state).
- **Three fast paths are kept, each measured against its plain form** (`column-read.md`): the 16-byte `u128` blend for `FIXED_LEN_BYTE_ARRAY(16)` (the copying loop in its place: +17.1% on `flba16_delta_prefix/read`), nullable 16-byte rows decoded in blocks and spread from a table (in place, a copy per run: +56.5% on `flba16_delta_prefix_nullable_half/read`, part of it the blend's), and skips that rebuild only their last value, back to front (every value front to back: +277% to +337% on `read_sparse`). The `u128` blend on variable-width `BYTE_ARRAY` behind a `total_usize <= 16` branch regressed short strings by +73.9% (branch misprediction on 8..=24B strings) and was reverted.
- **Both Step 3c encodings accept empty all-null pages** (either an empty values section or zero-count length streams with no payload bytes), as arrow-rs and parquet-java emit them.

Settled by Step 4a (2026-12-02):

- **One canonical `ColumnReader::read` path; ancestors travel on `ColumnOutput`.** `ColumnOutput::with_ancestors(&mut ancestors)` attaches optional `&mut [AncestorValidity]` alongside `with_offsets` and `with_validity`, keeping a single `ColumnReader::read` entry point instead of a second `read_with_ancestors` method. Flat callers pay nothing when `ancestors` is empty.
- **Distinct, indexed ancestor errors.** `ReadError::InvalidAncestorThreshold { index, threshold, max }` and `ReadError::AncestorValidityTooSmall { index, threshold, needed, found }` identify the offending ancestor buffer rather than overloading leaf `ValidityTooSmall`.
- **Single-pass leaf + ancestor decoding with `BitCursor`, 2-bit bit-planes, and SWAR.** Unpacking 2-bit definition levels to `[u8; 64]` and running scalar loops + per-block `BitWriter`s left mixed `def_max` 2–3 reads at 0.44–0.47x `arrow-rs` (`primitives::bitmap` 40.5% and `primitives::bitpack` 16.7% of total time). Replacing those with direct 2-bit bit-plane compaction (`walk_bit_packed_2bit` / `LevelRun::BitPlanes2`), exact 8-lane SWAR `levels_ge_mask_64` for `bit_width` `3..=8`, stack-streamed `BitCursor`s (up to 8 ancestors inline), and inline 1–2 byte varint headers cut `int32_struct_d2/d3` mixed reads by **-55.2% to -64.5%** and mostly-valid reads by **-26.1% to -35.8%**, bringing Parkay to **1.02–1.29x `arrow-rs` 60.2.0** (with a bonus **-6.3%** win on flat 1-bit `int32_nullable_dense/read`) while keeping `LevelRleDecoder` at 12 bytes and `PageLevels` at 16 bytes ([`column-read.md`](../perf/column-read.md)).
- **`OutputFull` mid-page rollback restores ancestor null counts exactly.** When a variable-width `BYTE_ARRAY` page inside optional structs stops mid-page on `Stopped::OutputFull`, `ReadyPage::decode_step` calls `PageLevels::rewind_step` to roll back the level cursor and recount only the slots kept so every ancestor's `null_count` and bitmap bit offset remain exact on resume.
