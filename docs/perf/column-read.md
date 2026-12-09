# Reading a column chunk: sketch and measurements

> **Status (2026-12-09):** the sketch below was written before the code. Its expectations are hypotheses until the "Measurements" section confirms or corrects them, piece by piece as the reader is built; each later piece has its own sketch in its section. Measured so far: Step 2 (required and nullable flat fixed-width and `BYTE_ARRAY` columns, PLAIN and dictionary-encoded, materialized values and narrow codes, V1 and V2, Snappy/Gzip/Brotli/Zstd/LZ4 raw, CRC-32 checksums, UTF-8 validation), Step 3a (`FIXED_LEN_BYTE_ARRAY`, PLAIN `BOOLEAN` bitmaps, `INT96` and decimal conversions), Step 3b (`BYTE_STREAM_SPLIT`, `DELTA_BINARY_PACKED`, `RLE` booleans), Step 3c (`DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`), Step 3d (`ALP`), Step 4a (optional structs), the stack staging buffer alignment audit & `arrow-rs` reference refresh (2026-12-04), the pre-4b `src/column/` cleanup (2026-12-07), and Step 4b (repeated data: lists, nested lists, byte-array lists, V2 compressed lists, and V1/V2 repeated skips, 2026-12-09). One earlier item remains open: "Open: entries bound by per-step work (Step 3a)". The design is in [`docs/subsystems/columns.md`](../subsystems/columns.md).

Reading is sans-I/O, so network and storage cost is the caller's: the number of ranges it fetches. The core spends memory and CPU.

## Memory

- **Per column:** one decompressed page and, when values are materialized, one decoded dictionary rounded up to a power of two. Both are kept at their high-water size and reused.
- **Per thread:** codec contexts.
- **Output:** the caller's, sized by the batch. The core adds no copy of it.
- **Uncompressed pages** are decoded from the caller's bytes in place and use no page scratch.

## CPU: the floors

| Floor | What it stands for |
|---|---|
| `memcpy` of the output | Memory bandwidth. No reader can produce output bytes faster than it can write them. |
| Decompression alone | The codec's own rate into a reused buffer. For compressed data nothing above it can be faster. |
| `memcpy` of output after decompression | The two together: the least a reader of compressed PLAIN data can do. |

Rates are reported in decoded (output) bytes per second, because the copy floor applies to output bytes.

## CPU: expected cost of each stage

| Stage | Expected cost | Why |
|---|---|---|
| Page header | Negligible for pages of ordinary size | A few tens of bytes at Thrift's rate, once per page. Visible only for chunks of very many tiny pages. |
| Checksum | A small fraction of decompression | `crc32fast` runs at about copy speed over the stored bytes (`dependencies.md`). |
| Decompression | The largest cost whenever a codec is used | Bounded by the codec, not by Parkay. The work here is to add nothing: one call, a reused context, no zero-fill, no second copy. |
| Levels to validity | Copy speed over one bit per row | A shifted copy and a popcount for bit-packed groups; a fill for repeated runs. |
| PLAIN fixed-width, required | The `memcpy` floor | It is a copy. |
| PLAIN fixed-width, nullable | One more pass over the output | Dense values are spread into rows by validity bits, branch-free. Dense nulls and no nulls should both be cheap; mixed validity is the case to watch. |
| Bit-unpacking | Well below copy speed per output byte, constant per value | Each width is a fixed pattern of shifts and masks the compiler can vectorize. Short runs pay for choosing a kernel per run. |
| Dictionary gather | Near copy speed while the dictionary fits in cache; bounded by cache misses beyond that | One load per row at an index the data chooses. |
| PLAIN byte arrays | Bounded by a per-value chain for short strings and by copy speed for long ones | Each length is known only after the one before it, as in a Thrift walk, so the lengths pass is a chain of dependent steps. The bytes then move in one copy. |
| UTF-8 validation | A fraction of the copy | `simdutf8` over each page's string bytes. |

## What to watch

- **Uncompressed PLAIN required integers should sit at the `memcpy` floor.** If they do not, framing or the call structure is costing something and that is fixed before anything else is tuned.
- **Compressed data should sit at decompression plus one copy.** The gap between Parkay and that sum is the number to drive down.
- **Short strings.** The lengths chain is the one stage with a structural bound below copy speed when values are walked one at a time. `columns.md` ("Short strings") lists the designs that avoid the walk; each is measured against the plain walk before it is kept.
- **Short runs.** Real dictionary columns average a few groups per bit-packed run, so the cost of choosing a kernel per run must stay small next to the run's own work.
- **Large dictionaries.** Once a dictionary leaves the cache, gathering is bound by misses and no kernel changes that; the saving is in not materializing at all (dictionary codes).

## Acceptance targets

Relations, not absolute times, as for opening a file:

- Faster than arrow-rs configured to do the least work, on every fixture.
- Within a small factor of the matching floor above, with the factor recorded per fixture and explained by a profile.

## Fixtures

The corpus is in `bench-support/src/columns.rs` and grows with the reader. Built so far: `int32` and `int32_small_pages` (required, PLAIN, uncompressed), `int32_snappy` and `int32_snappy_random`, `int32_zstd` and `int32_zstd_random`, `int32_lz4_raw` and `int32_lz4_raw_random`, CRC-stamped `int32_crc` and `int32_lz4_raw_crc`; nullable flat fixed-width `int32_nullable_none`, `int32_nullable_sparse`, `int32_nullable_half`, `int32_nullable_dense`, `int64_nullable_half`, and `int32_nullable_v2_lz4_raw`; PLAIN `BYTE_ARRAY` `byte_array_short`, `byte_array_const`, `byte_array_long`, `byte_array_utf8`, `byte_array_nullable_half`, and `byte_array_short_lz4_raw`; and dictionary-encoded `int32_dict_pow2`, `int32_dict_nonpow2`, `int32_dict_large`, `int32_dict_nullable_half`, `byte_array_dict_short`, and `byte_array_dict_nullable_half`; and `FIXED_LEN_BYTE_ARRAY` `flba16`, `flba16_nullable_half`, `flba16_dict`, `flba12_nullable_half`, `flba12_dict`, and `flba2_nullable_half`; Gzip and Brotli `int32_gzip`, `int32_gzip_random`, `byte_array_short_gzip`, `int32_brotli`, `int32_brotli_random`, and `byte_array_short_brotli`; `BOOLEAN` `bool`, `bool_nullable_half`, and `bool_nullable_sparse`; and converted `int96`, `int96_nullable_half`, `decimal16`, `decimal16_nullable_half`, `decimal16_dict`, `decimal5`, `decimal5_nullable_half`, `decimal5_dict`, and `decimal_byte_array`. Four entries measured below were later removed as duplicates (see "Corpus pruned" below).

## Measurements

M3 Max, release build, `cargo xtask bench --bench column`. Numbers are copied from `cargo xtask report`; baselines are named. Every entry decodes 64 MiB of values (64 Mi rows, 8 MiB of bitmap, for `BOOLEAN`; 64 MiB of output for converted entries) in batches of 8,192 rows into one reused buffer.

### The walking skeleton: required PLAIN uncompressed values (2026-11-25)

Baseline `col-skel1`, against the reference saved the same day.

| Entry | `memcpy` | `read` | `arrow_read` | `skip` | `arrow_skip` |
|---|---|---|---|---|---|
| `int32` (pages of 20,480 rows, 80 KiB) | 894.54 µs | 957.79 µs | 2.021 ms | 31.66 µs | 110.13 µs |
| `int64` (pages of 20,480 rows, 160 KiB) | 919.84 µs | 934.85 µs | 1.571 ms | 16.29 µs | 55.50 µs |
| `int32_small_pages` (pages of 1,024 rows, 4 KiB) | 997.95 µs | 1.755 ms | 5.480 ms | 620.49 µs | 3.121 ms |

The pages of `int32` and `int64` are the writer's default: arrow-rs ends a page at 20,000 rows or 1 MiB, whichever comes first.

- **Pages of ordinary size read at the copy floor.** `read` is 1.6% (`int64`) and 7.1% (`int32`) above `memcpy`. The floor itself moves by more than that from run to run: the three `memcpy` rows do the same work and differ by 12%. `memcpy` is saved with the reference, not in the run it is compared with, so a gap this small is not resolved.
- **Finding a page costs about 40 ns.** `int32_small_pages` has 16,384 pages; `skip` reads only their headers and takes 620.49 µs, which is 38 ns a page. `read` there is `memcpy` plus 46 ns a page. That is the Thrift walk over a header of about 19 bytes, and a new cache line for each.
- **This is left as it is.** Writers cap a page at about 1 MiB or 20,000 rows, so the per-page cost is spread over 20,000 rows or more: two thousandths of a nanosecond a row. `int32_small_pages` is twenty times denser in headers than that on purpose. A decoder that matches the header's usual bytes directly would cut most of the 40 ns, as `try_fold_short_i32_triple_list` once did for encoding statistics (since removed, `docs/perf/open.md`); it is worth writing only if a profile of a realistic file shows page headers.
- **Rejected:** `#[inline]` on `read_encoding`, the one call left in the header decoder, which a profile put at 7.8% of `skip`. Paired run `col-inl1`: `read` +0.7%, `skip` +0.2%, both within noise.

### Snappy, and decompressing into the caller's buffer (2026-11-25)

Baseline `col-snap1`, against a reference saved minutes before it. `int32_snappy` holds 4-byte values that repeat in short runs, in pages of the default size. `decompress` is the `snap` crate decompressing the same values, a page at a time, into one reused buffer: the floor for this column. `read_wide` reads in batches of 65,536 rows, which hold whole pages, so each page is decompressed straight into the batch; `read`, in batches of 8,192 rows, decompresses each page into the reader's scratch and copies it out.

| Entry | `decompress` | `read` | `read_wide` | `arrow_read` | `arrow_read_wide` |
|---|---|---|---|---|---|
| `int32_snappy` | 32.843 ms | 33.513 ms | 33.205 ms | 35.744 ms | 35.192 ms |

- **The reader adds 1.1% to the codec when a page fits the batch, and 2.0% when it does not.** The difference between the two, 0.9%, is the copy out of scratch that decompressing into the output avoids. A batch of 8,192 rows never has room for a page of 20,480, so that path serves callers that read in large batches; for the rest the copy is the cost of a batch smaller than a page.
- **All of the time is the codec.** A profile of `read` (`col-snapread`) puts 97.5% in `snap`'s decoder and 2.1% in the copy. The column decodes at 1.86 GiB/s where the uncompressed one decodes at 63 GiB/s. Nothing in Parkay can move this number; only a faster Snappy decoder can. `docs/perf/dependencies.md` chose `snap` over the C++ library, which measured moderately faster, and said to revisit if a profile showed Snappy decoding mattered. This is that profile.
- **Skipping never decompresses.** `skip` over the compressed column takes 30.32 µs, the same as over the uncompressed one (30.11 µs).
- **arrow-rs is 6% to 7% behind**, because it runs the same `snap` decoder and that is nearly all of the work.

The uncompressed entries in the same run, since the read loop gained a branch on where a page's values are:

| Entry | `memcpy` | `read` | `read_wide` | `skip` |
|---|---|---|---|---|
| `int32` | 877.42 µs | 985.30 µs | 976.05 µs | 30.11 µs |
| `int64` | 905.47 µs | 966.23 µs | 962.71 µs | 15.88 µs |
| `int32_small_pages` | 906.72 µs | 1.745 ms | 2.048 ms | 629.35 µs |

- **`read` is 7% (`int64`) to 12% (`int32`) above `memcpy` here, against 2% to 7% in `col-skel1`.** The two runs are separate builds whose benchmark code differs, so they cannot be paired. A profile (`col-read2`) of `int32/read` puts 95.4% of it in the copy and 4.3% in the reader, of which 1.9% is finding pages. So the reader's own share is small, and most of the gap to the floor is the copy itself running slower than the floor's: the floor copies from one aligned buffer in whole batches, and a read copies from wherever each page's bytes fall in the file, in pieces that end at page boundaries.
- **`read_wide` on `int32_small_pages` is 17% slower than `read`.** The likely cause, not confirmed by a profile: a batch of 65,536 rows is 256 KiB, which no longer stays in the core's first-level cache, and it is filled 4 KiB at a time. Not looked into further: the entry is the deliberately dense one.

#### Is decompressing into the output worth keeping? (paired run `scratch-only`)

The alternative is one path: every compressed page goes through the reader's scratch and is copied out. It is simpler, and an error can never leave decompressed bytes in the caller's buffer. It was built and paired against the code above (a = with the direct path, b = scratch only). `int32_snappy_random` was added for this: the values of `int32`, which Snappy cannot shrink and so stores as they are, making decompression close to a copy.

| Entry | Workload | Direct path | Scratch only | Change |
|---|---|---|---|---|
| `int32_snappy` | `read` | 33.515 ms | 33.693 ms | +0.6% slower |
| `int32_snappy` | `read_wide` | 33.100 ms | 33.681 ms | +1.8% slower |
| `int32_snappy_random` | `read` | 2.989 ms | 2.987 ms | no difference |
| `int32_snappy_random` | `read_wide` | 1.172 ms | 2.967 ms | +152.9% slower |

- **On values Snappy shrinks, the direct path is worth 2% at most.** That alone would not pay for a second path.
- **On values Snappy cannot shrink, it is worth 2.5 times.** Decompression is then a copy at 53 GiB/s, and the scratch adds a second copy of the whole page. Columns of this kind are common: floats, hashes, identifiers, anything already compressed.
- **The direct path is kept.** `read` is the same in both because a batch of 8,192 rows never has room for a page of 20,480, so it takes the scratch either way.
- **Why the scratch path runs at ~21 GiB/s (profiled 2026-11-27):** A profile of `int32_snappy_random/read` puts **98.5%** in `_platform_memmove` and only **0.7%** in `ColumnReader`: 67.5% inside `snap`'s literal copy (`file -> scratch`) and 30.8% inside the scratch-to-output copy (`scratch -> batch`). `arrow-rs` hits the same ~20–23 GiB/s wall on this fixture, so it is not reader overhead. In `read_wide` (75% direct) and `decompress`, the destination buffer is never read back (`black_box(decoded)` is a compiler fence, not a load), so `_platform_memmove` streams cleanly into it; in `read` and `scratch-only`, `scratch` is read back into cache before the next page overwrites it, roughly doubling the cost of `snap`'s literal `memmove` alongside the second copy. Note that a real caller reading `batch` after `read_wide` will read those lines back too, so the real-world direct-path win on incompressible pages is closer to eliminating one full copy (~1.5–2x) than 2.5x.

### Zstd (`zstd`) and LZ4 raw (`lzzzz`) (2026-11-27)

#### LZ4 raw: `lz4_flex` (`safe-decode`) vs `lz4_flex` (default) vs `lzzzz` (C `liblz4`)

Initial measurement (`col-codecs1`) with `lz4_flex` in `safe-decode` mode put `int32_lz4_raw/read` at 27.382 ms (97.2% in `lz4_flex::block::decompress_safe`, 0.2% in `ColumnReader`), with `skip` at 30.09 µs (vs 107.63 µs in `arrow-rs`), and no regression on uncompressed or Snappy entries (`int32/read` 956.74 µs, `int64/read` 925.26 µs, `int32_small_pages/read` 1.720 ms, `int32_snappy/read` 33.759 ms, `int32_snappy_random/read_wide` 1.167 ms). Cargo feature unification had also pulled `safe-decode` onto `arrow-rs` in that reference build (29.690 ms); standalone `parquet`/`arrow-rs` runs `lz4_flex`'s default pointer-based decoder.

Four clean 6-round paired A/B runs (0.0% `scan` control drift, `p <= 0.05` sign test) compared all three candidates end to end through `ColumnReader::read`:
1. `lz4-safe-vs-unsafe-runs` & `lz4-safe-vs-unsafe-rand`: `lz4_flex` `safe-decode` vs `lz4_flex` default/pointer mode.
2. `lz4-unsafe-vs-c-runs` & `lz4-unsafe-vs-c-rand`: `lz4_flex` default/pointer mode vs `lzzzz` 2.0.0 (`LZ4_decompress_safe`).

| Entry | Workload | `lz4_flex` safe | `lz4_flex` default (vs safe) | `lzzzz` C `liblz4` (vs default) |
|---|---|---|---|---|
| `int32_lz4_raw` | `read` | 27.374 ms (2.28 GiB/s) | 21.500 / 22.249 ms (**-21.4%**) | **16.211 ms** (3.86 GiB/s, **-27.5%**) |
| `int32_lz4_raw` | `read_wide` | 26.933 ms (2.32 GiB/s) | 20.764 / 21.594 ms (**-22.5%**) | **15.629 ms** (4.00 GiB/s, **-27.6%**) |
| `int32_lz4_raw_random` | `read` | 3.286 ms (19.02 GiB/s) | **2.653 / 2.655 ms** (**-19.3%**) | 3.215 ms (19.44 GiB/s, +21.2%) |
| `int32_lz4_raw_random` | `read_wide` | 1.253 ms (49.90 GiB/s) | 1.633 / 1.593 ms (+30.9%) | **1.248 ms** (50.09 GiB/s, **-21.8%**) |

*(The two numbers shown for `lz4_flex` default are its paired medians in the first and second A/B pairs respectively; each percentage is the exact paired median delta from its own run.)*

- **Switched LZ4 to `lzzzz` (`liblz4`).** On compressible LZ4 pages (`int32_lz4_raw`), C `liblz4` (`LZ4_decompress_safe`, fully bounds-checked) is 27.5–27.6% faster than `lz4_flex` default (~41–42% faster than `safe-decode`), hitting 4.00 GiB/s on `read_wide` and ~1.4x faster than standalone `arrow-rs`. On incompressible `read_wide`, it matches the 50.09 GiB/s memory-bandwidth ceiling (~2.45x vs `arrow-rs`).
- **Why `lz4_flex` default flips between the two incompressible workloads:** its 16-byte manual copy loop keeps `scratch` warm in L1/L2 for the immediate re-read on 8,192-row `read`, whereas `_platform_memmove` (used by both `safe-decode` and `liblz4`) uses streaming stores that saturate DRAM on direct-path `read_wide` (50 GiB/s) but evict `scratch` on `read`.

#### Zstd: `zrip` 0.8.25 vs C `zstd` (paired 6-round runs `zrip-vs-zstd-runs`, `zrip-vs-zstd-rand`)

Initial measurement (`col-codecs1`) with pure-Rust `zrip` 0.8.25 put `int32_zstd/read` at 54.411 ms (+0.8% over `zrip`'s own 53.990 ms floor, 0.2% in Parkay), trailing `arrow-rs`'s C `libzstd` (48.660 ms) at **0.89x**, and `zrip` lacked a direct `&mut [u8]` slice API. Paired 6-round A/B runs (`a` = `zrip` 0.8.25, `b` = C `zstd` via `zstd_safe::DCtx`, 0.0% `scan` control drift, `p <= 0.05` sign test):

| Entry | Workload | `zrip` (`.a`) | C `zstd` (`.b`) | Change | `arrow-rs` | vs `arrow-rs` |
|---|---|---|---|---|---|---|
| `int32_zstd` | `read` | 54.585 ms ± 0.6% | 47.396 ms ± 0.1% | **-13.2% faster** | 48.660 ms | **1.03x** |
| `int32_zstd` | `read_wide` | 54.566 ms ± 0.6% | 46.961 ms ± 0.1% | **-14.0% faster** | 48.183 ms | **1.03x** |
| `int32_zstd_random` | `read` | 2.961 ms ± 1.2% | 2.974 ms ± 0.2% | +0.5% slower | — | — |
| `int32_zstd_random` | `read_wide` | 2.936 ms ± 0.6% | 1.172 ms ± 0.5% | **-60.0% faster** | — | — |

- **Switched Zstd to `zstd` (`libzstd`).** C `zstd` flips `int32_zstd` from 0.89x to **1.03x vs `arrow-rs`**, unlocks the 2.51x direct-to-output win on incompressible `int32_zstd_random/read_wide` (53.33 GiB/s), and lets every compressed codec share one slice-based `Codecs::decompress` path.

### Page CRC-32 checksums (`crc32fast`) (2026-11-27)

Run `crc-check1` confirmed zero regression on non-CRC files (`column_int32/read` 937.13 µs ± 0.2%, `column_int32_small_pages/read` 1.700 ms ± 0.3%, `column_int32_lz4_raw/read` 15.608 ms ± 0.2%).

Run `crc-on-off` (0.0% `scan` CI across all three entries) measured full roundtrip reads on 64 MiB CRC-stamped fixtures (`int32_crc`, `int32_lz4_raw_crc`, `int32_zstd_crc`, 80 KiB default pages) with `ReadOptions::verify_checksums` on vs off:

| Entry | Workload | CRC on (default) | CRC off (`_no_crc`) | Marginal CRC cost |
|---|---|---|---|---|
| `int32_crc` | `read` | 1.467 ms ± 0.4% (42.61 GiB/s) | 950.91 µs ± 0.1% (65.73 GiB/s) | +516 µs (+54.3%, ~121 GiB/s) |
| `int32_crc` | `read_wide` | 1.507 ms ± 0.1% (41.46 GiB/s) | 938.99 µs ± 0.1% (66.56 GiB/s) | +568 µs (+60.5%, ~110 GiB/s) |
| `int32_lz4_raw_crc` | `read` | 16.064 ms ± 0.6% (3.89 GiB/s) | 15.709 ms ± 0.1% (3.98 GiB/s) | +355 µs (+2.3%) |
| `int32_lz4_raw_crc` | `read_wide` | 15.332 ms ± 0.1% (4.08 GiB/s) | 15.105 ms ± 0.1% (4.14 GiB/s) | +227 µs (+1.5%) |
| `int32_zstd_crc` | `read` | 46.132 ms ± 0.2% (1.35 GiB/s) | 46.124 ms ± 0.2% (1.36 GiB/s) | +8 µs (+0.02%, noise) |
| `int32_zstd_crc` | `read_wide` | 45.793 ms ± 0.1% (1.36 GiB/s) | 45.719 ms ± 0.1% (1.37 GiB/s) | +74 µs (+0.16%) |

- **Compressed columns pay 0–2.3% for CRC verification.** Even next to LZ4 raw at 4.0 GiB/s, verifying per-page CRCs adds only 1.5–2.3% end to end; next to Zstd it is indistinguishable from noise.
- **Uncompressed CRC-stamped columns stay above 41 GiB/s** (+516–568 µs over the 66 GiB/s copy floor — a marginal hash rate of ~110–121 GiB/s, because the CRC pass brings each 80 KiB page into cache ahead of the copy), and callers can turn it off per chunk via `ReadOptions::with_verify_checksums(false)`.
- **Skipping never hashes page bodies:** `skip` took 34.67–37.49 µs across all three CRC-stamped entries.

#### `crc32fast` 1.5.6 vs `crc-fast` 1.10.0 (quick paired 6-round run `crc32fast-vs-crc-fast`)

Paired 6-round `--quick` comparison (`a` = `crc32fast 1.5.6`, `b` = `crc-fast 1.10.0` `Crc32IsoHdlc`, 0.0–0.1% `scan` control drift, `p <= 0.05` sign test):

| Entry | Workload | `crc32fast` 1.5.6 (`.a`) | `crc-fast` 1.10.0 (`.b`) | Change |
|---|---|---|---|---|
| `int32_crc` | `read` | **1.533 ms ± 0.2%** (40.76 GiB/s) | 1.800 ms ± 1.3% (34.72 GiB/s) | +17.3% slower |
| `int32_crc` | `read_wide` | **1.516 ms ± 0.2%** (41.23 GiB/s) | 1.759 ms ± 1.2% (35.52 GiB/s) | +16.1% slower |
| `int32_lz4_raw_crc` | `read` | 16.939 ms ± 1.9% (3.69 GiB/s) | 16.487 ms ± 1.2% (3.79 GiB/s) | -2.6% faster |
| `int32_lz4_raw_crc` | `read_wide` | 16.225 ms ± 2.2% (3.85 GiB/s) | 16.234 ms ± 1.7% (3.85 GiB/s) | +0.1% (`~`) |

- **Kept `crc32fast 1.5.6`.** On uncompressed 80 KiB pages (`int32_crc`, where CRC dominates the difference), `crc32fast 1.5.6` is 16–17% faster end to end than `crc-fast 1.10.0` (~1.5x faster on the CRC pass itself) with zero transitive runtime dependencies (`crc-fast` pulls 5 extra crates).

### Nullable flat fixed-width columns (`src/kernel/`) (2026-11-27)

Added 7 nullable 64 MiB fixtures covering 0% (`none`), ~1% (`sparse`), ~50% (`half`), and ~90% (`dense`) random nulls, `W = 4` (`int32`) and `W = 8` (`int64`), V1 and V2 data pages, and V2 LZ4 raw compression. Note that `arrow_read` / `arrow_read_wide` use `parquet`'s low-level `get_typed_column_reader::read_records`, which outputs dense values plus `Vec<i16>` definition levels without spreading values into Arrow row slots or packing a validity bitmap, whereas Parkay produces Arrow-ready spread values, validity bitmap, and `null_count`.

- **Zero regression on required columns (full AC run `nullable-final`):** `column_int32/read` 945.81 µs ± 0.0% (66.08 GiB/s, 1.90x vs `arrow-rs`), `column_int32/read_wide` 938.15 µs ± 0.1% (66.62 GiB/s, 1.56x), `column_int64/read` 928.02 µs ± 0.0% (67.35 GiB/s, 1.60x), `column_int32_lz4_raw/read_wide` 16.009 ms ± 0.0% (3.90 GiB/s, 1.53x).
- **Whole-page skipping on nullable chunks never decodes levels or decompresses values (`nullable-final`):** V1 `skip` takes 31.87–32.91 µs (`int32`, 3.12–3.23x vs `arrow-rs`) and 16.38 µs (`int64`, 3.13x), matching required columns; V2 `skip` takes 43.10–43.20 µs (vs 124.21–125.97 µs in `arrow-rs`, 2.88–2.92x faster).

#### Initial kernels (`nullable-v1`, full) vs optimized kernels (`nullable-final`, full)

Profiles of `nullable-v1` exposed three bottlenecks: (1) un-inlined `spread_byte` with mispredicting `0x00`/`0xFF` branches (75.5% of `half`, 46.3% of `dense`, 30.7% of `sparse`), (2) per-run `memset` calls inside `fill_bits` on 1–12 byte repeated runs in `dense` (19.5%) and `sparse` (24.6%), and (3) per-byte `ldrb` + GPR↔NEON popcount latency in `spread_values`. Replacing those with a 64-bit register `BitWriter` accumulator in `BitRleDecoder::decode_validity`, an out-of-line (`#[inline(never)]`) 1 KiB packed 8-lane LUT (`SPREAD_PACKED`) with paired stores in `spread_branchless`, and an out-of-line `trailing_zeros` scatter loop (`spread_sparse_valid`) for dense nulls (`valid_count * 4 <= row_count`) cut end-to-end times by 1.3–2.4x in full AC-powered run `nullable-final` (beating `arrow-rs` on every workload):

| Entry | Workload | `nullable-v1` (full) | `nullable-final` (full) | Change | `arrow-rs` | vs `arrow-rs` |
|---|---|---|---|---|---|---|
| `int32_nullable_none` | `read` | 971.96 µs ± 0.0% (64.30 GiB/s) | 978.92 µs ± 0.1% (63.85 GiB/s) | +0.7% | 2.811 ms | **2.87x** |
| `int32_nullable_none` | `read_wide` | 969.89 µs ± 0.1% (64.44 GiB/s) | 975.72 µs ± 0.1% (64.06 GiB/s) | +0.6% | 2.751 ms | **2.82x** |
| `int32_nullable_sparse` | `read` | 6.614 ms ± 0.0% (9.45 GiB/s) | 5.132 ms ± 0.1% (12.18 GiB/s) | **-22.4%** | 7.605 ms | **1.48x** |
| `int32_nullable_sparse` | `read_wide` | 7.015 ms ± 0.0% (8.91 GiB/s) | 5.107 ms ± 0.3% (12.24 GiB/s) | **-27.2%** | 7.307 ms | **1.43x** |
| `int32_nullable_half` | `read` | 6.928 ms ± 0.2% (9.02 GiB/s) | 4.089 ms ± 0.1% (15.29 GiB/s) | **-41.0%** | 4.445 ms | **1.09x** |
| `int32_nullable_half` | `read_wide` | 9.502 ms ± 0.2% (6.58 GiB/s) | 4.018 ms ± 0.0% (15.56 GiB/s) | **-57.7%** | 4.044 ms | **1.01x** |
| `int32_nullable_dense` | `read` | 20.839 ms ± 0.1% (3.00 GiB/s) | 9.018 ms ± 0.0% (6.93 GiB/s) | **-56.7%** | 16.422 ms | **1.82x** |
| `int32_nullable_dense` | `read_wide` | 21.820 ms ± 2.1% (2.86 GiB/s) | 8.972 ms ± 0.1% (6.97 GiB/s) | **-58.9%** | 16.685 ms | **1.86x** |
| `int64_nullable_half` | `read` | 3.632 ms ± 0.1% (17.21 GiB/s) | 2.046 ms ± 0.1% (30.55 GiB/s) | **-43.7%** | 2.589 ms | **1.27x** |
| `int64_nullable_half` | `read_wide` | 3.844 ms ± 0.1% (16.26 GiB/s) | 2.002 ms ± 0.1% (31.21 GiB/s) | **-47.9%** | 2.329 ms | **1.16x** |
| `int32_nullable_v2_half` | `read` | 6.948 ms ± 0.0% (9.00 GiB/s) | 4.122 ms ± 0.1% (15.16 GiB/s) | **-40.7%** | 4.413 ms | **1.07x** |
| `int32_nullable_v2_half` | `read_wide` | 9.526 ms ± 0.1% (6.56 GiB/s) | 3.968 ms ± 0.1% (15.75 GiB/s) | **-58.3%** | 4.067 ms | **1.03x** |
| `int32_nullable_v2_lz4_raw` | `read` | 18.606 ms ± 0.0% (3.36 GiB/s) | 15.681 ms ± 0.0% (3.99 GiB/s) | **-15.7%** | 20.030 ms | **1.28x** |
| `int32_nullable_v2_lz4_raw` | `read_wide` | 20.942 ms ± 0.1% (2.98 GiB/s) | 15.613 ms ± 0.0% (4.00 GiB/s) | **-25.4%** | 19.451 ms | **1.25x** |

- **All-valid nullable pages sit at the copy floor:** `int32_nullable_none` reads at **63.85–64.06 GiB/s** (within ~3.5% of required `int32` at 66.08–66.62 GiB/s, **2.82–2.87x faster** than `arrow-rs`), because `BitRleDecoder::classify` detects the single repeated-`1` run and takes the direct copy + `fill_bits` path.
- **Mixed 50% nulls run at ~1.0 cycle/row in pure safe scalar Rust:** `int32_nullable_half` reaches **15.29–15.56 GiB/s**, `int32_nullable_v2_half` reaches **15.16–15.75 GiB/s**, and `int64_nullable_half` reaches **30.55–31.21 GiB/s** (~0.24 ns/row), beating `arrow-rs`'s unspread `read_records` on both `read` and `read_wide`. Outlining `spread_branchless` and `spread_sparse_valid` (`#[inline(never)]`) with paired stores (`*dst_8 = [v0..v7]`) hoisted `SPREAD_PACKED`'s `adrp`/`add` out of the inner loop and fused 8 `str w` into 4 `stp w, w`, cutting `half`/`int64_half` by an extra 2–3% (`nullable-opt2` -> `nullable-final`) and flipping `half/read_wide` above `arrow-rs`.
- **V1 and V2 uncompressed nullable read at identical speed** (4.089 ms vs 4.122 ms on `read`, 4.018 ms vs 3.968 ms on `read_wide`).

### PLAIN `BYTE_ARRAY` columns (`src/kernel/byte_array.rs`) (2026-11-28)

Added 6 PLAIN `BYTE_ARRAY` 64 MiB (decoded string bytes) fixtures: `byte_array_short` (4..=16 byte variable-length ASCII), `byte_array_const` (fixed 10-byte ASCII identifiers), `byte_array_long` (256..=1024 byte ASCII), `byte_array_utf8` (8..=24 byte multi-byte UTF-8), `byte_array_nullable_half` (4..=16 byte ASCII, ~50% random nulls), and `byte_array_short_lz4_raw` (4..=16 byte repeating pool, LZ4 raw). `read_utf8` enables `ReadOptions::with_validate_utf8(true)` (`simdutf8`).

- **Baseline profiles (`ba-base`, pure per-value `copy_from_slice` walk):**
  - `byte_array_short/read` (48.770 ms, 1.28 GiB/s): **87.8%** in `_platform_memmove` + `DYLD-STUB$$memcpy`, 11.8% in `decode_plain_byte_arrays`. Every short string paid a function call to `memmove` and internal length-dispatch mispredicts.
  - `byte_array_const/read` (13.981 ms, 4.47 GiB/s): **74.8%** in `_platform_memmove` + `memcpy` stub (predictable length, but still a `memmove` call per value), 24.7% in `decode_plain_byte_arrays`.
  - `byte_array_nullable_half/read` (77.092 ms, 830 MiB/s — behind `arrow-rs` at 64.736 ms): **54.7%** in `_platform_memmove`/`memcpy`, **35.9%** in per-bit branching `spread_offsets_in_place`, 7.5% in `decode_plain_byte_arrays`.
  - `byte_array_short/read_utf8` (52.550 ms): **81.3%** `memmove`, 10.7% decode, **6.3%** per-offset boundary check in `validate_utf8_byte_arrays`, only **1.2%** in `simdutf8` NEON.
  - `byte_array_short_lz4_raw/read_wide` (54.612 ms): **50.1%** `memmove`, **37.7%** `LZ4_decompress_safe` (floor 22.202 ms), 11.5% decode.

#### Testing the short-string hypotheses (6-round paired A/B runs)

Each hypothesis from `docs/subsystems/columns.md` ("Short strings") was implemented and paired against the previous snapshot (`p <= 0.05` sign test, `scan` control drift <= 1.0%):

1. **Hypothesis 2 — 32-byte fixed-block copy (`ba-h2-q` vs `byte-array-baseline`, KEPT):** for `len <= 32` with `>= 32` bytes remaining in both `src` and `dst_values`, copy a `[u8; 32]` block (2x128-bit load/store) and advance by `len`.
   - `byte_array_short/read`: 50.053 ms -> **9.664 ms** (**-80.7%**, 6.47 GiB/s)
   - `byte_array_utf8/read`: 32.729 ms -> **6.178 ms** (**-81.1%**, 10.12 GiB/s)
   - `byte_array_const/read`: 14.339 ms -> **8.211 ms** (**-42.7%**, 7.61 GiB/s)
   - `byte_array_long/read`: 2.928 ms -> 2.906 ms (`~`)
2. **Hypothesis 1a — constant-length guess-and-verify (`ba-h1a-q` vs `ba-h2`, KEPT):** when the first three values share a length `len0` in `1..=32`, verify 8 length prefixes in parallel with XOR+OR and copy 8 blocks (`decode_const_len_blocks::<16>` / `::<32>`), falling back cleanly on any mismatch.
   - `byte_array_const/read`: 8.215 ms -> **3.194 ms** (**-61.1%**, 19.57 GiB/s)
   - `short` (-0.1% `~`), `utf8` (-0.1% `~`), `long` (0.0% `~`).
3. **Profile-driven LUT offset spread + ASCII fast path in UTF-8 (`ba-lut-utf8-q` vs `ba-h1a`, KEPT):** replaced per-bit branching in `spread_offsets_in_place` with a branchless 1 KiB packed 8-lane LUT (`SPREAD_OFFSET_LUT`), added `values.is_ascii()` fast path before `simdutf8` + branchless boundary accumulation in `validate_utf8_byte_arrays`.
   - `byte_array_nullable_half/read`: 39.766 ms -> **13.796 ms** (**-65.3%**, 4.53 GiB/s)
   - `byte_array_short/read_utf8`: 14.107 ms -> **10.380 ms** (**-26.4%**, 6.02 GiB/s; marginal ASCII UTF-8 cost dropped to +0.72 ms ≈ 87 GiB/s)
   - `byte_array_utf8/read_utf8`: 14.005 ms -> **13.547 ms** (**-3.2%**, 4.61 GiB/s)
4. **Hypothesis 1b — zero-byte prefix scan (`ba-h1b-q` vs `ba-lut-utf8`, REJECTED):** 64-byte SWAR scan for `[len, 0, 0, 0]` prefixes + parallel verification + 32-byte fixed-block copy.
   - `byte_array_short/read`: 9.660 ms -> 31.122 ms (**+222.3% slower**)
   - `byte_array_utf8/read`: 6.176 ms -> 25.167 ms (**+307.5% slower**)
   - `byte_array_long/read`: 2.916 ms -> 3.000 ms (**+2.7% slower**)
   - *Why:* H2 already hits ~5.8 cycles/string with zero mispredicts (L1D load-to-use floor). Scalar SWAR zero-masking, serial `trailing_zeros` bit extraction, and straddling-tail re-scans cost ~18–24 cycles/string.
5. **Hypothesis 4 — direct-to-output decompression + in-place compaction (`ba-h4` vs `ba-lut-utf8`, full 6-round, REJECTED):** decompress compressed all-valid `BYTE_ARRAY` pages straight into `output.values` and strip length prefixes in place via `split_at_mut` 32-byte fixed-block copies.
   - `byte_array_short_lz4_raw/read`: 30.244 ms ± 2.3% -> 30.344 ms ± 2.1% (+0.2% `~`)
   - `byte_array_short_lz4_raw/read_wide`: 30.393 ms ± 1.8% -> 30.320 ms ± 1.8% (+0.2% `~`, 0 faster / 0 slower)
   - *Why:* unlike fixed-width columns (where direct decompression eliminates the decode copy entirely), `BYTE_ARRAY` still requires a full compacting pass to strip 4-byte length prefixes and write 32-bit offsets, and the ~280 KiB reused `scratch` buffer is already L2-resident.

#### Baseline (`ba-base`, full) vs final (`ba-final`, full) vs `arrow-rs`

| Entry | Workload | `ba-base` (full) | `ba-final` (full) | Change | `arrow-rs` | vs `arrow-rs` |
|---|---|---|---|---|---|---|
| `byte_array_short` | `read` | 48.770 ms ± 0.1% (1.28 GiB/s) | **9.660 ms ± 0.0%** (6.47 GiB/s) | **-80.2%** | 59.516 ms | **6.16x** |
| `byte_array_short` | `read_utf8` | 52.550 ms ± 0.0% (1.19 GiB/s) | **10.380 ms ± 0.0%** (6.02 GiB/s) | **-80.2%** | — | — |
| `byte_array_short` | `skip` | 13.13 µs ± 0.2% | **13.67 µs ± 0.1%** | +4.1% | 43.216 µs | **3.16x** |
| `byte_array_const` | `read` | 13.981 ms ± 0.1% (4.47 GiB/s) | **3.182 ms ± 0.0%** (19.64 GiB/s) | **-77.2%** | 62.926 ms | **19.78x** |
| `byte_array_const` | `skip` | 13.12 µs ± 0.5% | **13.92 µs ± 0.1%** | +6.1% | 43.410 µs | **3.12x** |
| `byte_array_long` | `read` | 2.780 ms ± 0.0% (22.48 GiB/s) | **2.938 ms ± 0.0%** (21.28 GiB/s) | +5.7% | 4.092 ms | **1.39x** |
| `byte_array_long` | `read_utf8` | 3.817 ms ± 0.1% (16.37 GiB/s) | **3.559 ms ± 0.1%** (17.56 GiB/s) | **-6.8%** | — | — |
| `byte_array_long` | `skip` | 2.60 µs ± 0.2% | **2.67 µs ± 0.1%** | +2.7% | 8.573 µs | **3.21x** |
| `byte_array_utf8` | `read` | 31.677 ms ± 0.1% (1.97 GiB/s) | **6.164 ms ± 0.0%** (10.14 GiB/s) | **-80.5%** | 38.915 ms | **6.31x** |
| `byte_array_utf8` | `read_utf8` | 38.843 ms ± 0.1% (1.61 GiB/s) | **12.907 ms ± 0.0%** (4.84 GiB/s) | **-66.8%** | — | — |
| `byte_array_utf8` | `skip` | 8.42 µs ± 0.3% | **8.72 µs ± 0.2%** | +3.6% | 27.196 µs | **3.12x** |
| `byte_array_nullable_half` | `read` | 77.092 ms ± 0.1% (830 MiB/s) | **13.799 ms ± 0.0%** (4.53 GiB/s) | **-82.1%** | 64.736 ms | **4.69x** |
| `byte_array_nullable_half` | `skip` | 26.54 µs ± 0.2% | **27.96 µs ± 0.3%** | +5.4% | 86.303 µs | **3.09x** |
| `byte_array_short_lz4_raw` | `read` | 54.776 ms ± 0.0% (1.14 GiB/s) | **31.810 ms ± 0.0%** (1.96 GiB/s) | **-41.9%** | 94.604 ms | **2.97x** |
| `byte_array_short_lz4_raw` | `read_wide` | 54.612 ms ± 0.1% (1.14 GiB/s) | **31.717 ms ± 0.1%** (1.97 GiB/s) | **-41.9%** | 96.360 ms | **3.04x** |
| `byte_array_short_lz4_raw` | `skip` | 12.95 µs ± 0.1% | **13.48 µs ± 0.2%** | +4.1% | 42.356 µs | **3.14x** |

- **Zero regression on fixed-width columns (full run `ba-fw-check`):** `column_int32/read` 960.80 µs ± 0.0% (65.05 GiB/s, 1.82x vs `arrow-rs`), `column_int32/read_wide` 940.94 µs ± 0.0% (66.42 GiB/s, 1.57x), `column_int32_lz4_raw/read` 16.687 ms ± 0.1% (3.75 GiB/s, 1.49x), `column_int32_lz4_raw/read_wide` 15.998 ms ± 0.0% (3.91 GiB/s, 1.51x), `column_int32_nullable_half/read` 3.484 ms ± 0.0% (17.94 GiB/s), `column_int32_nullable_half/read_wide` 3.384 ms ± 0.0% (18.47 GiB/s).

### Dictionaries and dictionary codes (`src/kernel/{bitpack,rle,dictionary}.rs`, `src/column/dictionary.rs`) (2026-11-28)

Added 7 dictionary-encoded 64 MiB (decoded value bytes) fixtures written by `arrow-rs`: `int32_dict_pow2` (256 entries, 8-bit indices, power-of-two width — zero index validation), `int32_dict_nonpow2` (200 entries, 8-bit indices — per-block max validation), `int32_dict_large` (65,536 entries, 16-bit indices, 256 KiB dictionary out of L1 cache), `int32_dict_nullable_half` (256 entries, ~50% random nulls), `byte_array_dict_short` (256 short strings 4..=16 bytes), `byte_array_dict_short_lz4_raw` (same with LZ4 raw compression), and `byte_array_dict_nullable_half` (256 short strings, ~50% random nulls). Each entry benchmarks both materialized reads (`read`, `read_wide`, `read_utf8`) and narrow dictionary codes (`read_codes`, `read_wide_codes`: `read_dictionary` once + `u8`/`u16` code pages).

- **Zero regression on PLAIN columns (full run `dict-base`):** `column_int32/read` 942.50 µs ± 0.7% (66.31 GiB/s, 1.85x vs `arrow-rs`), `column_int32/read_wide` 943.86 µs ± 0.2% (66.22 GiB/s, 1.56x), `column_byte_array_short/read` 9.650 ms ± 0.0% (6.48 GiB/s).

#### Testing Hypothesis 3 & nullable dictionary optimizations

1. **Hypothesis 3 — fixed 32-byte short-string dictionary slots (`dict-h3-read` vs `dict-base`, full 6-round paired A/B, KEPT):** A profile of `byte_array_dict_short/read` (`dict-base`) put **93.0%** of runtime in `decode_dict_byte_arrays_dense` (`gather_byte_arrays`), dominated by the `[start, len]` indirection into `dict_values` plus per-value copy branches. When every entry in a `BYTE_ARRAY` dictionary fits in 32 bytes (and `entry_count <= 65_536`), `DictionaryBuffer` stores power-of-two `short_slots: Vec<[u8; 32]>` + `short_lens: Vec<u8>` so `gather_byte_arrays_short_slots` issues a direct 32-byte load and 32-byte store with zero indirection (`p <= 0.05` sign test, 0.0% `scan` control drift):
   - `byte_array_dict_short/read`: 8.177 ms ± 0.4% (7.64 GiB/s) -> **5.831 ms ± 0.5%** (10.72 GiB/s, **-28.6% faster**)
   - `byte_array_dict_nullable_half/read`: 12.160 ms ± 0.3% (5.14 GiB/s) -> **9.806 ms ± 0.2%** (6.37 GiB/s, **-19.4% faster**)
2. **Nullable dictionary code spread fusion + branchless tail staging (`dict-fused-spread` vs `dict-h3-snap`, 6-round paired `--quick`):** A profile of `int32_dict_nullable_half/read` put 40.9% in `spread_branchless::<4>`, 18.6% in `gather_fixed::<4>`, and 13.1% in `_platform_memset`/`_platform_memmove` from re-zeroing `index_buf` on every 512-row block plus per-bit tail mispredicts in `spread_tail_bits`.
   - **Fused `spread_codes_u8/u16/u32` (KEPT):** eliminated the staging buffer and separate write pass, cutting `int32_dict_nullable_half/read_codes` by **-12.2%** (7.458 ms -> **6.544 ms**).
   - **Fused `spread_gather_fixed` (REJECTED):** regressed `int32_dict_nullable_half/read` by **+2.8%** (7.902 ms -> 8.118 ms) because branchless 8-lane LUT lookup loaded dictionary entries for the 50% null lanes too.
   - **Hoisted `index_buf` + branchless 15-element tail staging in `spread_branchless` (KEPT):** keeping dense gather for `FixedGather` while hoisting `index_buf` once per batch and staging the final `< 8` valid elements of each 512-row block through `SPREAD_PACKED` cut `int32_dict_nullable_half/read` from 7.813 ms -> **7.181 ms** (-8.1%), `int32_dict_nullable_half/read_codes` from 7.199 ms -> **5.973 ms** (-17.0%), and `byte_array_dict_nullable_half/read_codes` from 5.935 ms -> **5.011 ms** (-15.6%) in full run `dict-final`.

#### Final measurements (`dict-final`, full) vs `arrow-rs` and floors

| Entry | Workload | `dict-base` (full) | `dict-final` (full) | `arrow-rs` | vs `arrow-rs` |
|---|---|---|---|---|---|
| `int32_dict_pow2` | `read` | 3.680 ms ± 0.0% (16.98 GiB/s) | **3.676 ms ± 0.1%** (17.00 GiB/s) | 5.202 ms | **1.42x** |
| `int32_dict_pow2` | `read_wide` | 3.985 ms ± 0.1% (15.68 GiB/s) | **3.994 ms ± 0.0%** (15.65 GiB/s) | 5.398 ms | **1.35x** |
| `int32_dict_pow2` | `read_codes` | 1.781 ms ± 0.1% (35.10 GiB/s) | **1.787 ms ± 0.2%** (34.98 GiB/s) | — | — |
| `int32_dict_pow2` | `skip` | 44.51 µs ± 0.1% | **45.15 µs ± 0.8%** | 129.09 µs | **2.86x** |
| `int32_dict_nonpow2` | `read` | 4.153 ms ± 0.0% (15.05 GiB/s) | **4.184 ms ± 0.0%** (14.94 GiB/s) | 5.220 ms | **1.25x** |
| `int32_dict_nonpow2` | `read_wide` | 4.483 ms ± 0.1% (13.94 GiB/s) | **4.509 ms ± 0.0%** (13.86 GiB/s) | 5.422 ms | **1.20x** |
| `int32_dict_nonpow2` | `read_codes` | 2.004 ms ± 0.1% (31.19 GiB/s) | **2.009 ms ± 0.1%** (31.12 GiB/s) | — | — |
| `int32_dict_nonpow2` | `skip` | 44.51 µs ± 0.2% | **45.92 µs ± 0.4%** | 131.13 µs | **2.86x** |
| `int32_dict_large` | `read` | 9.696 ms ± 0.1% (6.45 GiB/s) | **10.004 ms ± 0.1%** (6.25 GiB/s) | 11.116 ms | **1.11x** |
| `int32_dict_large` | `read_wide` | 9.776 ms ± 0.2% (6.39 GiB/s) | **10.089 ms ± 0.4%** (6.19 GiB/s) | 10.225 ms | **1.01x** |
| `int32_dict_large` | `read_codes` | 2.553 ms ± 0.2% (24.48 GiB/s) | **2.552 ms ± 0.1%** (24.49 GiB/s) | — | — |
| `int32_dict_large` | `skip` | 45.55 µs ± 0.5% | **46.06 µs ± 0.2%** | 128.99 µs | **2.80x** |
| `int32_dict_nullable_half` | `read` | 7.813 ms ± 0.1% (8.00 GiB/s) | **7.181 ms ± 0.0%** (8.70 GiB/s) | 6.136 ms* | **0.85x*** |
| `int32_dict_nullable_half` | `read_wide` | 8.090 ms ± 0.1% (7.73 GiB/s) | **7.419 ms ± 0.1%** (8.42 GiB/s) | 6.043 ms* | **0.81x*** |
| `int32_dict_nullable_half` | `read_codes` | 7.199 ms ± 0.1% (8.68 GiB/s) | **5.973 ms ± 0.0%** (10.46 GiB/s) | — | — |
| `int32_dict_nullable_half` | `skip` | 46.10 µs ± 0.1% | **46.11 µs ± 0.2%** | 138.21 µs | **3.00x** |
| `byte_array_dict_short` | `read` | 8.194 ms ± 0.0% (7.63 GiB/s) | **5.858 ms ± 0.0%** (10.67 GiB/s) | 38.209 ms | **6.52x** |
| `byte_array_dict_short` | `read_utf8` | 8.194 ms ± 0.0% (7.63 GiB/s) | **5.850 ms ± 0.1%** (10.68 GiB/s) | — | — |
| `byte_array_dict_short` | `read_wide` | 8.348 ms ± 0.0% (7.49 GiB/s) | **5.966 ms ± 0.0%** (10.48 GiB/s) | 40.341 ms | **6.76x** |
| `byte_array_dict_short` | `read_codes` | 790.64 µs ± 0.1% (79.05 GiB/s) | **792.79 µs ± 0.1%** (78.84 GiB/s) | — | — |
| `byte_array_dict_short` | `skip` | 17.98 µs ± 0.3% | **18.38 µs ± 0.1%** | 52.11 µs | **2.83x** |
| `byte_array_dict_short_lz4_raw` | `read` | 8.204 ms ± 0.1% (7.62 GiB/s) | **5.852 ms ± 0.0%** (10.68 GiB/s) | 38.333 ms | **6.55x** |
| `byte_array_dict_short_lz4_raw` | `read_wide` | 8.348 ms ± 0.1% (7.49 GiB/s) | **5.961 ms ± 0.0%** (10.48 GiB/s) | 40.500 ms | **6.79x** |
| `byte_array_dict_short_lz4_raw` | `read_codes` | 794.31 µs ± 0.1% (78.68 GiB/s) | **794.98 µs ± 0.1%** (78.62 GiB/s) | — | — |
| `byte_array_dict_short_lz4_raw` | `skip` | 18.09 µs ± 0.2% | **18.40 µs ± 0.1%** | 52.12 µs | **2.83x** |
| `byte_array_dict_nullable_half` | `read` | 12.148 ms ± 0.0% (5.14 GiB/s) | **9.796 ms ± 0.0%** (6.38 GiB/s) | 39.310 ms | **4.01x** |
| `byte_array_dict_nullable_half` | `read_wide` | 12.485 ms ± 0.0% (5.01 GiB/s) | **10.146 ms ± 0.0%** (6.16 GiB/s) | 43.037 ms | **4.24x** |
| `byte_array_dict_nullable_half` | `read_codes` | 5.935 ms ± 0.0% (10.53 GiB/s) | **5.011 ms ± 0.0%** (12.47 GiB/s) | — | — |
| `byte_array_dict_nullable_half` | `skip` | 36.38 µs ± 0.4% | **36.55 µs ± 0.2%** | 110.06 µs | **3.01x** |

*\*Note on `int32_dict_nullable_half`: `arrow_read` uses `parquet`'s low-level `read_records`, which writes only the ~8.3M dense non-null values (32 MiB) plus `Vec<i16>` definition levels without spreading into Arrow row slots or building a validity bitmap; Parkay spreads all 16.7M rows (64 MiB), packs the validity bitmap, and counts nulls (~3.5 ms of the 7.181 ms is the spread + validity pass itself, and `read_codes` at 5.973 ms is faster than `arrow_read`).*

- **Power-of-two skipping of index validation is measurable:** `int32_dict_pow2/read` (256 entries, 8-bit indices) runs at **3.676 ms** vs `int32_dict_nonpow2/read` (200 entries, per-block max validation) at **4.184 ms** (~0.51 ms for checking the block maximum across 16.7M indices).
- **UTF-8 validation on dictionary strings is free per row:** `byte_array_dict_short/read_utf8` (5.850 ms) is identical to `read` (5.858 ms), because UTF-8 is validated once when the 256-entry dictionary page is loaded.
- **Dictionary codes eliminate cache-miss and string-copy bottlenecks:** skipping materialization cuts `int32_dict_large` by **3.92x** (10.004 ms -> **2.552 ms**, 24.49 GiB/s) and cuts `byte_array_dict_short` by **7.39x** (5.858 ms -> **792.79 µs**, **78.84 GiB/s**, **48x faster** than `arrow-rs` materialized).
- **Skipping never loads the dictionary or decompresses data pages:** `skip` across all 7 dictionary fixtures runs **2.80x–3.01x faster** than `arrow-rs` (18.38–46.11 µs).

### Simplifying `src/column/` to one path per step (2026-11-28)

`src/column/` was rewritten for the "Performance vs. Complexity" rules in `AGENTS.md`, as `src/thrift/` was in `e627960`. This entry records what the simplification cost and bought.

**What changed.** `reader.rs`, `page.rs`, and `dictionary.rs` went from 4,182 to 3,226 lines including tests. Every `unreachable!` in `src/column/` (13) and the one in `src/kernel/dictionary.rs` are gone.

- One page loop in `read` for fixed-width values, dictionary codes, and byte arrays (three before), one way for a page to become ready, and one place where levels become validity bits (five before).
- `skip` only counts rows. A page is prepared by the `read` that needs it, which then passes over the rows skipped. This removed the skip-side prepare path, the special case for required PLAIN pages, and re-decompressing a page whose scratch a late dictionary load had taken.
- A dictionary page is always recorded first and loaded in one place, before a read prepares a page, so the flag that said whether to defer it is gone.
- A nullable batch of byte arrays, PLAIN or dictionary, decodes its dense values and spreads their offsets in place. The row-by-row PLAIN decoder that ran only when the values buffer might fill is deleted: `spread_offsets_in_place` now stops at the row that did not fit.
- The `u8`/`u16`/`u32` code kernels (nine functions) are three functions over `const W`.

**Measured.** Paired 6-round `--quick` runs against `e627960` (`p <= 0.05` sign test, `scan` drift up to 0.4%): `col-simplify-a` (strings, dictionaries, `int32`), `col-simplify-b` (fixed-width, nullable, codecs), and `col-simplify-d` (two string entries, on the final tree). These are `QUICK` runs: they were not repeated at full length.

| Entry | Workload | Before | After | Change |
|---|---|---|---|---|
| `int32_dict_pow2` | `read_codes` | 1.820 ms | 1.415 ms | -22.2% faster |
| `int32_dict_pow2` | `read_wide_codes` | 1.785 ms | 1.371 ms | -23.2% faster |
| `int32_dict_large` | `read_codes` | 2.562 ms | 1.983 ms | -22.6% faster |
| `int32_dict_nonpow2` | `read_codes` | 2.013 ms | 1.835 ms | -8.9% faster |
| `byte_array_dict_short` | `read_codes` | 795.04 µs | 721.72 µs | -9.3% faster |
| `int32_dict_nullable_half` | `read_codes` | 6.023 ms | 6.100 ms | +1.2% slower |
| `int32_dict_pow2` | `read` | 3.680 ms | 3.542 ms | -3.8% faster |
| `byte_array_dict_short` | `read` | 5.886 ms | 5.863 ms | -0.2% `~` |
| `byte_array_short` | `read` | 9.664 ms | 9.677 ms | +0.1% `~` |
| `byte_array_const` | `read` | 3.203 ms | 3.211 ms | +0.2% `~` |
| `byte_array_nullable_half` | `read` | 13.746 ms | 13.712 ms | -0.2% `~` |
| `int32_nullable_half` | `read` | 3.526 ms | 3.523 ms | +0.1% `~` |
| `int32_nullable_dense` | `read` | 8.092 ms | 7.935 ms | -2.0% faster |
| `int32_lz4_raw` | `read` | 16.468 ms | 16.649 ms | +0.9% `~` |
| `int32_zstd` | `read` | 47.471 ms | 47.419 ms | -0.1% `~` |
| `int32_snappy_random` | `read_wide` | 1.194 ms | 1.204 ms | +0.8% slower |
| `int32` | `read` | 969.09 µs | 992.18 µs | +2.4% slower |
| `int32` | `read_wide` | 947.36 µs | 961.98 µs | +1.5% slower |
| `int64` | `read` | 939.63 µs | 948.11 µs | +1.0% slower |
| `int32_nullable_none` | `read` | 1.005 ms | 1.025 ms | +2.1% slower |
| `int32_small_pages` | `read` | 1.983 ms | 2.075 ms | +4.9% slower |
| `int32_small_pages` | `read_wide` | 2.253 ms | 2.347 ms | +4.4% slower |

- **Dictionary codes are 9% to 23% faster.** The one code kernel over `const W` compiles to tighter loops than the three hand-written ones did. Nullable codes are about 1% slower. The size of the gain depends on the build it is compared with: in `col-simplify-d` the same commit's `byte_array_dict_short/read_codes` measured 1.262 ms, not 795.04 µs, against 719.92 µs after (-42.9%). The time after is stable across runs (719.92–721.72 µs); the time before is not, which was not looked into.
- **`skip` lost its `codecs` parameter after these runs**, since it never decompresses. That edit touches `benches/column.rs`, so it could not be paired against `e627960` and is not measured.
- **Strings, materialized dictionaries, nullable columns, and compressed columns are unchanged**, within 1%.
- **Reads that are nothing but a copy pay 1% to 2.4%.** `int32`, `int64`, and `int32_nullable_none` run at 62–66 GiB/s, where a page step is a few hundred nanoseconds of `memmove`; the shared step adds about 8 ns to each. A profile of `int32/read` puts 92.8% in `_platform_memmove` and 6.2% in the reader. This is accepted as the cost of one loop: it is a control-plane cost on the one workload with no data-plane work, and any codec hides it.
- **`int32_small_pages` pays 4.4% to 4.9%**, about 6 ns for each of its 16,384 pages. The fixture is twenty times denser in pages than writers produce.
- **Kept: a required PLAIN page with nothing to verify or decompress starts ready** (`ActivePage::new`, about 20 lines). Without it `int32_small_pages/read` was +16.6% and `int32/read` +3.5% (`col-simplify-a`, measured before it was restored); with it, +4.9% and +2.4% (`col-simplify-b`).
- **Not measured:** `#[inline]` on the per-step page call, tried against the residual cost above. Its run was stopped, so it is not in the tree.

### Simplifying `src/kernel/` (2026-11-28)

`src/kernel/` was simplified for the "Performance vs. Complexity" rules in `AGENTS.md`, pairing every code-vs-performance choice against `48fc45df37`.

**What changed.** `src/kernel/` went from 4,015 to 3,885 lines including tests (-130 lines, plus -15 lines in `src/column/dictionary.rs`), and the last `unreachable!` in `src/kernel/` (`bitpack.rs`) is gone.

- `rle.rs`: merged `read_rle_varint` and `read_rle_varint_multi` into one function; extracted shared `#[inline] read_run_header` used by both `BitRleDecoder::next_run` and `RleDecoder::next_run`; deduplicated `BitRleDecoder::{decode_validity, skip_validity}` via `#[inline(always)] walk_runs(..., Option<&mut BitWriter<'_>>)` and `RleDecoder::{decode_next_run, skip}` via `step_bit_packed(..., Option<&mut [u32]>)`.
- `dictionary.rs` & `src/column/dictionary.rs`: deleted `gather_byte_arrays_short_slots_repeated` (keeping `gather_byte_arrays_short_slots`, which saves 19–29%); condensed `gather_fixed`'s 8-wide chunk body to `std::array::from_fn`.
- `byte_array.rs` & `spread.rs`: condensed `decode_const_len_blocks`'s 8x manually unrolled verify/copy/offset blocks into compact `for lane in 0..8` loops + `std::array::from_fn`, and condensed 8-lane LUT unpacks in `spread_offsets` and `spread_byte_window` to `std::array::from_fn`.
- `bitmap.rs` & `bitpack.rs`: simplified `BitWriter::push_bits`'s 8-byte load to `first_chunk::<8>()`, and removed `unreachable!` from `unpack_groups_u32` (keeping the `1..=32` `const W` dispatch).

**Measured.** Paired 6-round `--quick` runs against `48fc45df37` on the final tree `c9428b9c57` (`p <= 0.05` sign test, `scan` drift up to 0.2%): `kernel-simplify-v3-null`, `kernel-simplify-v3-ba`, and `kernel-simplify-v3-dict`. These are `QUICK` runs: they were not repeated at full length.

| Entry | Workload | Before | After | Change |
|---|---|---|---|---|
| `int32_nullable_dense` | `read` | 7.906 ms | 7.839 ms | -0.8% faster |
| `int32_nullable_half` | `read` | 3.523 ms | 3.522 ms | -0.1% `~` |
| `int32_nullable_sparse` | `read` | 5.333 ms | 5.348 ms | +0.1% `~` |
| `byte_array_const` | `read` | 3.201 ms | 3.138 ms | -1.9% faster |
| `byte_array_nullable_half` | `read` | 13.708 ms | 13.713 ms | +0.1% `~` |
| `byte_array_short` | `read` | 9.676 ms | 9.675 ms | -0.0% `~` |
| `byte_array_dict_short` | `read` | 5.884 ms | 5.850 ms | -0.6% `~` |
| `int32_dict_nullable_half` | `read` | 7.203 ms | 7.136 ms | -0.9% faster |
| `int32_dict_pow2` | `read` | 3.548 ms | 3.537 ms | -0.3% `~` |

- **Zero regressions across all 9 kernel-exercising workloads**, with small wins on `byte_array_const/read` (-1.9%), `int32_dict_nullable_half/read` (-0.9%), and `int32_nullable_dense/read` (-0.8%).
- **Kept after exploratory paired runs proved their rent:**
  - `BitWriter::push_bits` 64-bit fast path + out-of-line `push_bits_streaming` + register-preserving `BitWriter` copy: deleting the fast path regressed `int32_nullable_dense/read` by +53.5% and `int32_nullable_sparse/read` by +12.8% (`kernel-simplify-null`); keeping the fast path without the struct copy still forced `acc`/`acc_bits`/`dst_byte` onto the stack (confirmed via `cargo xtask asm decode_validity`) and regressed `dense` by +15.4% and `sparse` by +8.8% (`kernel-simplify-v2-null`, alongside an uninlined closure and `read_run_header`).
  - `decode_const_len_blocks::<16>` alongside `::<32>`: collapsing both to `COPY_W = 32` regressed `byte_array_const/read` by +31.2% (`3.202 ms -> 4.201 ms`, `kernel-simplify-ba`), while keeping the `16`/`32` split with a compact `0..8` loop ran -1.9% faster.
  - 8-wide `as_chunks::<8>()` in `gather_fixed`: replacing it with a 1-by-1 `zip` regressed `int32_dict_pow2/read` by +79.9% (`3.547 ms -> 6.377 ms`) and `int32_dict_nullable_half/read` by +18.9% (`kernel-simplify-dict`), while condensing the 8-wide body to `std::array::from_fn` matched `HEAD`.

## Corpus pruned (2026-11-29)

A full column run was about 156 parkay cases, 21 minutes a process, so a 6-round `--against` run over the whole corpus took about 4 hours. Four entries and most `skip` cases repeated a measurement another entry already makes, and were removed. No reader code changed.

- **`int64` removed.** A required fixed-width read is a copy whatever the width: `int64/read` sat 1.6% above `memcpy` and `int32/read` 7.1%, both inside the floor's own 12% run-to-run spread. `int64_nullable_half` stays as the one 8-byte entry, because spreading values over nulls is built once per width.
- **`int32_nullable_v2_half` removed.** V1 and V2 uncompressed nullable pages read at the same speed (4.089 ms against 4.122 ms above). `int32_nullable_v2_lz4_raw` keeps V2's uncompressed levels in the corpus.
- **`byte_array_dict_short_lz4_raw` removed.** Its numbers matched `byte_array_dict_short` to within 0.1% on every workload (5.852 ms against 5.858 ms on `read`): dictionary codes are a small share of the bytes, so the codec does not show.
- **`int32_zstd_crc` removed.** The CRC's cost beside a codec is already shown by `int32_lz4_raw_crc`, and beside Zstd it was noise (+0.02%).
- **`skip` and `arrow_skip` run on 7 entries, not all.** A skip reads only page headers, so it measures page count and header kind. `SKIP_ENTRIES` in `benches/column.rs` keeps one entry of each kind.

Kept on purpose: `read_wide` on every entry (the batch size changes results on uncompressed entries too, such as `int32_small_pages` and the nullable ones), the three `*_random` entries (each codec stores incompressible pages its own way), and the `_no_crc` workloads (the paired CRC on/off comparison).

The corpus changed, so the saved `reference` is stale and snapshots taken before this change cannot be paired with the tree after it.

## One read path for the dictionary page, and smaller cleanups (2026-11-29)

A cleanup by the "Performance vs. Complexity" rules in `AGENTS.md`, 357 lines removed net from `src/` (`git diff --stat`: 581 added, 938 deleted, in-file tests included):

- **`read_dictionary` reads the dictionary page as the required PLAIN page it is.** It had its own fixed-width and `BYTE_ARRAY` decoders, a resume cursor (`DictionaryState::Reading`), a second buffer for a decompressed body (`DictionaryBuffer::page_body`), and its own `OutputFull` hint. The dictionary page is now an `ActivePage` held in `DictionaryState::Pending` and read by `ActivePage::read`, like a data page. `DictionaryState` has three states, not five. A fixed-width dictionary now also decompresses straight into the caller's buffer.
- **`ParsedPage` and `ParsedDictionaryPage` are gone.** `parse_page_header` builds the `PendingPage` and checks the header's sizes. The four values-size validators are one, `check_values_size`, and the size checks of a nullable page all run when it is prepared. Before this, a V2 page had some checked at its header, so a V2 page that was only skipped now reports those errors the way a V1 page always did: not at all.
- **`Option<Codec>` instead of `Codec::Uncompressed` and a `compressed` flag.** This removed the `debug_assert!(false)` arm in `Codecs::decompress`. The `unreachable!` in `page_header_decode` became a `PageType` enum.
- **Dictionary index loops:** `decode_nullable` and its two early returns were folded into one block loop in `decode_dict_emit`. The repeated-run shortcut for a block is kept, because nullable low-cardinality columns hit it and no corpus entry measures them.
- **One spread table:** the offset spread reads `SPREAD_PACKED` (inclusive rank = rank below + the row's bit), and `SPREAD_OFFSET_LUT` is gone.
- **Removed dead `internals` API:** `copy_bits_and_count_ones` and `RleDecoder::bit_width` are deleted, and `RleDecoder::decode_u32` moved into the tests.

Paired 6-round run `cleanup` (snapshot `cleanup-base` against the change), 11 entries chosen to cover each changed path, `scan` drift up to 0.1%. Report: 9 faster, 7 slower, 17 `~`, all within ±1.2%:

| Entry | Workload | Before | After | Change |
|---|---|---|---|---|
| `int32` | `read` | 1.004 ms | 995.39 µs | -0.8% faster |
| `int32_small_pages` | `read_wide` | 2.361 ms | 2.332 ms | -1.1% faster |
| `int32_dict_pow2` | `read` | 3.540 ms | 3.555 ms | +0.4% slower |
| `int32_dict_nullable_half` | `read_codes` | 6.056 ms | 6.124 ms | +1.2% slower |
| `byte_array_dict_nullable_half` | `read_codes` | 5.070 ms | 5.128 ms | +1.1% slower |
| `byte_array_dict_short` | `skip` | 18.51 µs | 18.70 µs | +1.2% slower |
| `byte_array_nullable_half` | `read_wide` | 14.066 ms | 14.113 ms | +0.3% slower |
| `int32_nullable_half` | `read_wide` | 3.414 ms | 3.427 ms | +0.4% slower |

The slowest results are nullable dictionary codes, at about 1%, which is likely the block loop now counting validity bits in steps that the removed early returns handled whole. That was judged worth the simpler code. The `skip` case is under the 2% that the README says a skip change needs before it is believed.

## One read path for loading the dictionary (2026-11-29)

- **`DictionaryBuffer::load` reads the dictionary page through `ActivePage::read`**, as `read_dictionary` and data pages do. A fixed-width dictionary is read straight into the dictionary's storage, decompressing into it when compressed. A `BYTE_ARRAY` dictionary is read as PLAIN strings and offsets, then turned into the `[start, len]` entries and short slots once per chunk. This deleted `load_body`, `load_fixed`, `load_byte_array`, and the second PLAIN decoder `decode_byte_array_dict`, with its error type and its own UTF-8 check. The cost is one reusable offsets buffer in `DictionaryBuffer`. The gather kernels are unchanged.
- `ActivePage::new` builds its stored-values page with `ReadyPage::plain`, which `ReadyPage::new` also uses, and `Metadata::extract` has one loop over the requested columns instead of one for each `Columns` variant.

Net 165 lines removed. Paired 6-round run `dictload` (snapshot `dictload-base` against the change) on 6 entries, measured with `--allow-noisy` (a browser helper at 53% of a core), so it shows only that nothing moved much: 0 faster, 0 slower, 10 `~`, every change within ±1.5% (`int32_small_pages/read` -1.5%, `byte_array_dict_short/read` +0.1%, `int32_dict_pow2/read` -0.4%).

## Gzip (`libdeflater`) and Brotli (`brotli-decompressor`) (2026-11-29)

Six fixtures: `int32_gzip`, `int32_gzip_random`, `byte_array_short_gzip`, and the same three for Brotli (gzip level 6, Brotli quality 1, the writers' defaults). Every run below is a paired 6-round run against snapshot `codec-base`, which reads gzip with `zlib-rs` 0.6.9 (raw DEFLATE, with the member headers and trailers read by Parkay) and Brotli with `brotli-decompressor` 6.4.0 allocating a fresh decoder state for each page. All candidates sat in one `Cargo.lock` and were chosen by a constant in `src/page/codec.rs`, which the paired tool requires. `scan` control drift was at most 0.5% in the candidate runs and 1.6% in `br-pool`.

### Gzip candidates

| Entry | Workload | `zlib-rs` (`.a`) | `zlib-ng` 2 through `flate2` (`gz-zlibng.b`) | `libdeflater` 1.26.1 (`gz-libdeflate.b`) |
|---|---|---|---|---|
| `int32_gzip` | `read` | 33.493 ms | 38.891 ms, +16.0% slower | 19.264 ms, **-42.5% faster** |
| `int32_gzip` | `read_wide` | 32.771 ms | 38.360 ms, +17.2% slower | 18.721 ms, **-42.9% faster** |
| `byte_array_short_gzip` | `read` | 39.065 ms | 39.023 ms, `~` | 23.967 ms, **-38.7% faster** |
| `byte_array_short_gzip` | `read_wide` | 39.046 ms | 39.088 ms, `~` | 24.266 ms, **-37.9% faster** |
| `int32_gzip_random` | `read` | 3.143 ms | 2.912 ms, -7.5% faster | 3.195 ms, +1.6% slower |
| `int32_gzip_random` | `read_wide` | 2.592 ms | 2.155 ms, -16.8% faster | 2.275 ms, -12.2% faster |

*(The `.a` column is from `gz-libdeflate`; each percentage is the paired change of its own run.)*

- **Chose `libdeflater` (C libdeflate).** About 40% faster than `zlib-rs` wherever DEFLATE has work to do, which is where the time is. `zlib-ng` is slower than `zlib-rs` on compressible pages, wins only on stored blocks, and needs `cmake` to build; libdeflate builds with `cc`, as `zstd-sys` and `lzzzz` do.
- **Cost: finding the end of a member.** `libdeflater`'s safe API returns the bytes written but not the bytes read, and a gzip page may hold several members (`concatenated_gzip_members.parquet` in parquet-testing does). A page of one member, which nearly all are, is one call plus a comparison of the input's last 4 bytes with the size. Otherwise the next member is found by searching for the trailer of the one just decompressed (`skip_gzip_member`, ~15 lines, safe Rust). libdeflate's `_ex` call returns the size directly, but only through `unsafe`. This replaced ~100 lines of header and trailer parsing that `zlib-rs` needed. The optional header checksum is no longer verified.
- The final code (`codec-final`) measures as the candidate did: `int32_gzip/read` 33.223 ms to 19.311 ms (-42.2%), `byte_array_short_gzip/read` 39.185 ms to 24.039 ms (-38.6%), `int32_gzip_random/read_wide` 2.594 ms to 2.265 ms (-12.7%).

### Brotli candidates

| Entry | Workload | `brotli-decompressor` allocating (`.a`) | `brotlic` 0.8.4, C (`br-brotlic.b`) | `unsafe` feature (`br-unsafe.b`) | Pooled buffers, final (`br-pool.b`) |
|---|---|---|---|---|---|
| `int32_brotli` | `read` | 84.638 ms | 89.396 ms, +5.6% slower | 82.942 ms, `~` | 81.972 ms, **-3.1% faster** |
| `int32_brotli` | `read_wide` | 83.418 ms | 87.368 ms, +4.6% slower | 82.391 ms, `~` | 80.624 ms, **-3.4% faster** |
| `byte_array_short_brotli` | `read` | 74.098 ms | 80.691 ms, +8.9% slower | 76.262 ms, +4.4% slower | 72.456 ms, **-2.3% faster** |
| `byte_array_short_brotli` | `read_wide` | 74.140 ms | 80.725 ms, +9.3% slower | 76.060 ms, +3.7% slower | 72.451 ms, **-2.3% faster** |
| `int32_brotli_random` | `read` | 6.969 ms | 4.307 ms, -39.2% faster | 6.995 ms, `~` | 3.099 ms, **-55.5% faster** |
| `int32_brotli_random` | `read_wide` | 6.317 ms | 3.338 ms, -47.8% faster | 6.322 ms, `~` | 2.907 ms, **-54.0% faster** |

*(The `.a` column is from `br-pool`; each percentage is the paired change of its own run.)*

- **Kept pure-Rust `brotli-decompressor`.** Google's C decoder (`brotlic`) is 5–9% slower on compressible pages. Its win on incompressible pages is not faster decoding: it is the per-page allocation the Rust decoder's default allocator pays, and the `unsafe` feature (unchecked indexing) buys nothing.
- **Reused the decoder's buffers** (`BrotliAllocator`, ~50 lines in `src/page/codec.rs`): an implementation of the crate's `Allocator` trait that lends the buffers of earlier pages and takes them back when the decoder state is dropped. This is the whole incompressible-page win (-54% to -55%) and 2–3% on compressible pages, and it makes steady-state Brotli reads allocation-free.
  - The crate's own `brotli_decode_prealloc` got -37% (`br-scratch`: `int32_brotli_random/read` 7.129 ms to 4.432 ms) but panics when its fixed pool runs out, which untrusted input could reach.
  - A first version that zero-filled each buffer it lent got only -17.3% on `int32_brotli_random/read` and was 7.2% slower on `read_wide` (`codec-final`). The decoder is a port of C code written for `malloc`, so only what a buffer grows by is filled.
- No `decompress` floor for Brotli: it would take a Brotli compressor, which Parkay does not depend on.

### Against `arrow-rs` and the floor

`arrow-rs` 60.2.0 reads gzip with `flate2` (`zlib-rs` backend, `MultiGzDecoder`) and Brotli with the `brotli` crate, whose decoder is `brotli-decompressor`; both go through `Read` adapters into a `Vec`. Reference saved after the final code (`reference`, unpaired, so compare loosely; Parkay's numbers are `codec-final.b` for gzip and `br-pool.b` for Brotli):

| Entry | Workload | Parkay | `arrow-rs` | Ratio | `decompress` floor |
|---|---|---|---|---|---|
| `int32_gzip` | `read` | 19.311 ms | 51.053 ms | 2.64x | 21.755 ms |
| `int32_gzip` | `read_wide` | 19.073 ms | 50.511 ms | 2.65x | |
| `byte_array_short_gzip` | `read` | 24.039 ms | 107.224 ms | 4.46x | 17.595 ms |
| `byte_array_short_gzip` | `read_wide` | 24.117 ms | 109.022 ms | 4.52x | |
| `int32_gzip_random` | `read` | 3.195 ms | 16.828 ms | 5.27x | 2.586 ms |
| `int32_gzip_random` | `read_wide` | 2.265 ms | 16.440 ms | 7.26x | |
| `int32_brotli` | `read` | 81.972 ms | 86.010 ms | 1.05x | |
| `int32_brotli` | `read_wide` | 80.624 ms | 85.630 ms | 1.06x | |
| `byte_array_short_brotli` | `read` | 72.456 ms | 127.104 ms | 1.75x | |
| `byte_array_short_brotli` | `read_wide` | 72.451 ms | 128.871 ms | 1.78x | |
| `int32_brotli_random` | `read` | 3.099 ms | 8.025 ms | 2.59x | |
| `int32_brotli_random` | `read_wide` | 2.907 ms | 7.827 ms | 2.69x | |

- The gzip floor recompresses the pages with libdeflate, so its stream is not the one in the file (which `arrow-rs` wrote with `zlib-rs`): on `int32_gzip` the floor's stream takes longer to inflate than the file's, and the read comes out under it. Read it as the order of magnitude, not as a bound.
- Compressible Brotli stays near `arrow-rs` on `INT32` because both spend the time in the same decoder.

## `FIXED_LEN_BYTE_ARRAY` and a run-time value width (2026-11-29)

Step 3a's first increment: the value model carries a run-time byte width (`ValueWidth`, never 0) instead of the two widths 4 and 8, and `FIXED_LEN_BYTE_ARRAY` columns of any `type_length` are read as stored, `type_length` bytes a row (Arrow's `FixedSizeBinary`).

### Cost sketch (written before the code)

| Stage | Floor | Expected |
|---|---|---|
| Required PLAIN, uncompressed | `memcpy` of the output | At the floor, as `int32`: the page is the output, whatever the width. |
| Required PLAIN, compressed | Decompression | At decompression alone when a batch takes a whole page (decompressed straight into the output, as for `INT32`), and decompression plus one copy otherwise. |
| Nullable PLAIN | `memcpy` plus one pass over the validity bits | `spread_values::<W>`'s 8-row table needs a constant width. For any other width, one copy per run of valid rows (`spread_values_width`): near the floor with few nulls, and bound by the cost of a copy call per run (a few ns) at 50% random nulls, where runs average two rows. |
| Dictionary gather | One load and store per row while the dictionary is in cache | With the width known only at run time every row is a `memcpy` call of `width` bytes, several times slower than a constant-width copy. A constant `W = 16` (UUIDs; decimals once converted) should be the one specialization worth its code; `W = 2` (float16) is plausible but rarer. |
| Dictionary codes | As for every type | The codes do not depend on the value width; the dictionary is read once into the caller's buffer. |
| `skip` | Page headers | Unchanged: no body is touched. |

The general path must work and be correct for every width first; a constant width is added only where a benchmark shows a meaningful win on its fixture.

### What was built

- **Value model.** `StoredForm::{Fixed(ValueWidth), ByteArray}` in `src/column/chunk.rs` is how a chunk's PLAIN and dictionary pages hold a value; `ValueWidth` is a `NonZeroU32`. The output form is derived from it in two places, `Chunk::values_layout` (public, `ValuesLayout::{Fixed { value_size }, Variable}`) and `values_decode` (`Decode` inside a read). Kernels are chosen by `match value_width.bytes()` once per decode step.
- **Kernels for any width** (`src/kernel/`): `spread_values_width` (one copy per run of valid rows, found 56 rows at a time with `trailing_zeros`/`trailing_ones`), `gather_fixed_width`, `fill_fixed_width` (doubling copies), and `spread_gather_fixed_width` (gathers each run of valid rows straight into place, since a run-time width does not bound a staging buffer). Copies of up to 32 bytes go through `copy_plain_value`'s fixed 32-byte block, as short strings do.
- **Constant widths kept:** 4 and 8 (as before), 16 for spreading and dictionary gather, and 2 for spreading. Each is one `match` arm over the existing `spread_values::<W>`/`gather_fixed::<W>`/`fill_fixed::<W>`.
- **Dictionary staging:** each emitter supplies its own staging block (`DenseEmit::DenseScratch`, `[[u8; W]; INDEX_BLOCK_LEN]` for `FixedGather<W>`, `()` otherwise) instead of one 4 KiB array sized for 8-byte values, and `decode_dict_fixed_rows` is out of line so a 16-byte emitter's 8 KiB block is not in the frame of every PLAIN page step.

### Measurements (2026-11-29)

All paired 6-round `--against` runs (`p <= 0.05` sign test, `scan` drift at most 0.1% unless noted). Snapshots: `flba-base` (before any change), `flba-runtime` (run-time-width kernels only, per-run and per-row `memcpy`), `flba-block` (32-byte block copies), and the final tree.

**A profile first.** On `flba-runtime`, `_platform_memmove` plus `DYLD-STUB$$memcpy` took 76% of `flba16_dict/read` and `flba16_nullable_half/read` and 71% of `flba12_dict/read`: one call of a run-time length per dictionary row, or per run of valid rows (two rows on average at half nulls).

**32-byte block copies for run-time widths** (`flba-block`, `flba-runtime` against it):

| Entry | Workload | `flba-runtime` | `flba-block` | Change |
|---|---|---|---|---|
| `flba2_nullable_half` | `read` | 56.824 ms | 22.103 ms | -61.1% faster |
| `flba12_nullable_half` | `read` | 11.417 ms | 7.294 ms | -36.2% faster |
| `flba16_nullable_half` | `read` | 6.884 ms | 5.204 ms | -24.7% faster |
| `flba12_dict` | `read` | 18.026 ms | 17.678 ms | -1.9% faster |
| `flba16_dict` | `read` | 10.807 ms | 13.017 ms | +20.5% slower |

Kept for the spread, where it pays at every width. In the dictionary gather it is a wash at 12 bytes and loses to `memcpy` at 16, which is why 16 got a constant width rather than relying on the block.

**Constant widths 2 and 16** (`flba-const`, `flba-block` against it):

| Entry | Workload | `flba-block` | Constant widths | Change |
|---|---|---|---|---|
| `flba16_dict` | `read` | 13.017 ms | 2.904 ms | -77.7% faster |
| `flba16_nullable_half` | `read` | 5.192 ms | 3.036 ms | -41.5% faster |
| `flba2_nullable_half` | `read` | 22.035 ms | 8.223 ms | -62.8% faster |
| `int32_dict_nullable_half` | `read` | 7.180 ms | 7.387 ms | +3.2% slower |

The `int32_dict_nullable_half` cost was the shared staging array growing from 4 to 8 KiB, zeroed once per step. With per-emitter staging (`flba-scratch`, also against `flba-block`) it is gone and the wins stay: `int32_dict_nullable_half/read` 7.180 ms to 7.146 ms (-0.4%, `~`), `/read_codes` 6.065 ms to 6.092 ms (+0.5%), `flba16_dict/read` 13.024 ms to 2.930 ms (-77.5%), `flba16_dict/read_codes` 350.03 µs to 350.95 µs (+0.2%), `flba16_nullable_half/read` 5.273 ms to 3.057 ms (-42.1%).

- **Kept: 16** (UUIDs now, 16-byte decimals after Step 3a's conversions). It is the one width where the general path is several times off: 4.8 GiB/s against 21.5 GiB/s for a dictionary of 256 entries.
- **Kept: 2 for spreading** (float16). The run copy is bound by one copy per run, and at 2 bytes a value that is most of the work. A 2-byte dictionary gather was not added: no fixture measures one, and the general gather is correct for it.
- **Not tried: 12, 20, 32.** `INTERVAL` (12) is rare, and the block copy already handles widths up to 32 without a call; a constant width would buy what 16 did on dictionaries only, for columns rarely dictionary-encoded.
- **Cost:** 3 dispatch arms (about 25 lines), monomorphized code for 3 more instances of existing kernels, and an associated type on the private `DenseEmit` trait. The run-time kernels are about 150 lines plus tests.

**Existing entries against `flba-base`** (run `flba-existing`: the final `src/` with the baseline benches restored and a temporary `Chunk::value_size` shim, since the paired tool requires identical benches; `scan` drift up to 0.8%):

| Entry | Workload | Before | After | Change |
|---|---|---|---|---|
| `int32` | `read` | 978.55 µs | 982.91 µs | +0.6% slower |
| `int32_small_pages` | `read` | 1.946 ms | 2.038 ms | +4.9% slower |
| `int32_lz4_raw` | `read` | 16.302 ms | 16.401 ms | +0.6% slower |
| `int32_nullable_half` | `read` | 3.522 ms | 3.522 ms | +0.1% `~` |
| `int32_nullable_dense` | `read` | 7.937 ms | 7.846 ms | -1.2% `~` |
| `int64_nullable_half` | `read` | 1.789 ms | 1.798 ms | +0.5% `~` |
| `int32_dict_pow2` | `read` | 3.530 ms | 3.534 ms | +0.1% `~` |
| `int32_dict_pow2` | `read_codes` | 1.390 ms | 1.399 ms | +0.6% slower |
| `int32_dict_large` | `read` | 10.100 ms | 10.138 ms | +0.5% `~` |
| `int32_dict_nullable_half` | `read` | 7.131 ms | 7.132 ms | -0.1% `~` |
| `int32_dict_nullable_half` | `read_codes` | 6.065 ms | 6.070 ms | +0.1% `~` |
| `byte_array_short` | `read` | 9.669 ms | 9.677 ms | +0.0% `~` |
| `byte_array_dict_short` | `read` | 5.828 ms | 5.833 ms | -0.0% `~` |
| `byte_array_dict_short` | `read_codes` | 708.62 µs | 709.52 µs | +0.2% `~` |

**`int32_small_pages` +4.9%** (open; see "Open: entries bound by per-step work" at the end of Step 3a). It repeated in three more paired runs (`flba-pages`: +5.2% `read`, +5.3% `read_wide`; `flba-frame`: +5.1%, +5.7%) after two changes aimed at it, neither of which moved it: passing a step's row count to `decode_plain_fixed_rows` instead of dividing by the width, and moving `decode_dict_fixed_rows` out of line (which cut `ActivePage::read`'s stack frame from 10.8 KiB to 2.6 KiB, against 6.7 KiB before this work). A 40-second profile of each tree (`pages-cur` and the baseline's) has one `memmove` call site, the same in both, and parkay's own code at the same share of the baseline's time (46.5% against 47.6%). The 5% is time inside `memmove` copying the same 4 KiB pages. It also shows with 65,536-row batches, whose buffer is page-aligned in both builds, so the cause is not the output buffer's alignment. Pages of the writers' default size (`int32`) are within 0.6%. The fixture is twenty times denser in pages than writers produce.

### Against `arrow-rs` and the floor

Run `flba-final` (unpaired, full) on the final tree, beside the reference saved on 2026-11-30 (`arrow-rs` 60.2.0 `read_records`, which writes dense values without spreading them over null rows, and `memcpy` of the output):

| Entry | Workload | Parkay | `arrow-rs` | Speedup | `memcpy` floor |
|---|---|---|---|---|---|
| `flba16` | `read` | 926.86 µs (67.43 GiB/s) | 24.672 ms | 26.62x | 890.67 µs |
| `flba16` | `read_wide` | 918.92 µs | 25.749 ms | 28.02x | |
| `flba16_nullable_half` | `read` | 3.065 ms (20.39 GiB/s) | 12.134 ms | 3.96x | 888.64 µs |
| `flba16_nullable_half` | `read_wide` | 3.033 ms | 13.529 ms | 4.46x | |
| `flba16_dict` | `read` | 2.939 ms (21.26 GiB/s) | 24.298 ms | 8.27x | 886.26 µs |
| `flba16_dict` | `read_codes` | 351.27 µs (177.92 GiB/s) | — | — | |
| `flba12_nullable_half` | `read` | 7.731 ms (8.08 GiB/s) | 16.197 ms | 2.10x | 889.51 µs |
| `flba12_dict` | `read` | 18.539 ms (3.37 GiB/s) | 32.491 ms | 1.75x | 895.29 µs |
| `flba12_dict` | `read_codes` | 467.57 µs | — | — | |
| `flba2_nullable_half` | `read` | 8.319 ms (7.51 GiB/s) | 97.508 ms | 11.72x | 859.92 µs |

- **Required PLAIN is at the copy floor** (4% above `memcpy`), as `int32` is.
- **Nullable 16-byte values run at 20 GiB/s**, as fast per byte as `int64_nullable_half` (34.8 GiB/s on half the rows' bytes); 2-byte values are bound by rows, not bytes (0.25 ns a row).
- **A 12-byte dictionary gather is the slow case** (3.4 GiB/s, 4.4 ns a row): one `copy_plain_value` per row plus a bounds check on the entry. It is still 1.75x `arrow-rs`. A constant width of 12 would close most of the gap, as 16 did, but `INTERVAL` columns are rare and rarely dictionary-encoded; it is left until a workload asks.

## `BOOLEAN` into an Arrow bitmap (2026-11-30)

Step 3a's second increment: flat PLAIN `BOOLEAN` columns, required and nullable, read into an Arrow bitmap (one bit per row, least significant bit first, the bit order PLAIN already stores). `RLE` booleans are Step 3b.

### Cost sketch (written before the code)

A row is one bit, so a batch of 8,192 rows is 1 KiB of output: every per-step and per-page cost weighs eight to sixty-four times more against the output than it does for `INT32` or `INT64`.

| Stage | Floor | Expected |
|---|---|---|
| Required PLAIN, uncompressed | `memcpy` of the output, plus a shift | A shifted bit copy, one load, two shifts, and a store per 64 rows; the page bits start at bit 0 of a byte, a batch's rows at any bit. Near `memcpy` per output byte, and per batch the page loop's fixed cost (a few tens of ns) is a large share of 1 KiB of work. |
| Required PLAIN, compressed | Decompression | The copy out of the scratch is an eighth of the scratch's size, so decompressing straight into the output saves little and needs the output to start on a byte; not built unless measured worth it. |
| Nullable PLAIN | Levels to validity (as for every type), plus the deposit | Each valid row takes the next dense bit, a software `PDEP` of the dense bits into the valid bits. A per-set-bit loop costs a few operations per valid row, so its cost follows the valid count: fine for few rows, slow at half nulls and at few nulls. A branchless word-level deposit should cost a constant per row, near 1 operation, and is compared with it. The dense bits start at any bit inside the page. |
| All-null rows | Levels alone | No values to decode. |
| `skip` | Page headers | Unchanged: a skip counts rows, and the values cursor (in bits) catches up when a read next needs the page. |
| Dictionary | — | The format has none for `BOOLEAN`. |

Fixtures (`bench-support/src/columns.rs`): `bool` (required, pages of 20,020 rows, so pages start inside a byte of most batches), `bool_nullable_half` (50% random nulls), and `bool_nullable_sparse` (1% nulls), each 64 Mi rows (8 MiB of values), against `arrow-rs` (`read_records` into a `Vec<bool>`, one byte per value, without a bitmap) and `memcpy` of the output.

### What was built

- **Value model.** `StoredForm::Bits` (`src/column/chunk.rs`) is the stored form; `ValuesLayout::Bitmap` and `Decode::Bits` are the output forms derived from it. How a row takes up the values buffer is one internal fact, `RowSize::{Bytes(u32), Bit, Varies}` (`Decode::row_size`, `src/column/page.rs`), and the read path branches on it once per step: a bitmap is handed whole to every step, which finds its rows at the step's first row's bit, exactly as the validity bitmap is. A bitmap's steps advance no slice; the call's growth in `values_size` is computed once from its rows, so `ColumnOutput::values_size` is `row_count.div_ceil(8)` however many calls filled the batch.
- **Kernels.** `copy_bits` (required and all-valid rows) is `BitWriter::push_bits` with its popcount made a const parameter, so values pay for none and validity keeps the fused count. `spread_bits` (nullable rows) deposits the dense bits over the valid rows 56 rows at a time, one table lookup per byte of validity; `bits_at` (moved from `spread.rs` to `bitmap.rs`) loads 56 bits from any bit of a borrowed slice without padding.
- **Framing.** An all-valid page holds exactly `n.div_ceil(8)` bytes, a mixed page no more, checked from the header or the levels; a mixed page's exact size is checked at its last row. A dictionary page in a `BOOLEAN` chunk is `PageError::UnexpectedDictionary`; a dictionary-encoded data page finds no dictionary (`PageError::DictionaryMissing`); `RLE` values are `Unsupported::Encoding(Rle)`. A footer claiming dictionary pages for a `BOOLEAN` chunk is not believed, so codes are never offered.
- **Not built: decompressing straight into the output.** It would need the batch to start on a byte boundary, and what it saves, the copy out of the scratch, is the shifted copy `bool` measures below (about 0.6 ms for 8 MiB of output, most of it per-step and per-page cost), small beside decompressing the same pages. Not measured: no fixture compresses booleans.

### Measurements (2026-11-30)

Paired 6-round `--against` runs (`p <= 0.05` sign test, `scan` drift at most 0.5%). Snapshots: `bool-base` (before any change), `bool-perbit` (per-set-bit deposit), `bool-table` (byte-table deposit), `bool-cold` (the table plus the cold `bits_at` tail).

**A profile first.** On `bool-perbit`, the deposit (inlined into `ReadyPage::decode_rows`) took 88.2% of `bool_nullable_half/read` and 86.3% of `bool_nullable_sparse/read`, levels to validity about 7%. On `bool/read`, the shifted copy (`push_bits_streaming::<false>`) took 42.4%, the byte-aligned copies it hands to `memmove` 10.5%, and finding the 3,277 pages (`page_begin`) 13.4%.

**The deposit: three designs** (`bool-perbit` against the table, run `deposit-table`; the table against Hacker's Delight 7-5 `expand`, run `deposit-hd`):

| Entry | Workload | Per set bit | Byte table | Word-level `expand` |
|---|---|---|---|---|
| `bool_nullable_half` | `read` | 33.043 ms | 10.523 ms (-68.2%) | 17.962 ms (+70.0% on the table) |
| `bool_nullable_half` | `read_wide` | 32.035 ms | 10.011 ms (-68.8%) | — |
| `bool_nullable_sparse` | `read` | 50.316 ms | 17.591 ms (-65.1%) | 24.437 ms (+38.9% on the table) |
| `bool_nullable_sparse` | `read_wide` | 50.267 ms | 17.241 ms (-65.7%) | — |

- **Kept: the byte table.** For each 8-bit validity mask and each value of as many bits as the mask has set (`3^8` = 6,561 entries, padded to 8 KiB so a masked index needs no bounds check), the deposited byte; 7 lookups per 56 rows, no branch on the bits, and only a shift by the byte's popcount carried from one lookup to the next. It costs about 60 lines with its compile-time builder and stays in L1.
- **Rejected: one pass per set bit.** Its cost follows the valid rows, and a 1% null rate is its worst case, not its best.
- **Rejected: `expand`.** Branchless over the whole word, but six dependent rounds of prefix XORs per word cost more than seven independent lookups.
- **Not tried: x86 `PDEP`.** It needs `unsafe` intrinsics and a run-time feature check, and the reference machine is aarch64, which has no such instruction.

**Two hints on the kernels** (`bool-table` against `bool-cold`, run `bits-at-cold`; `bool-cold` against the final copy, runs `shift-pairs` and `shift-pairs2`):

| Change | Entry | Before | After | Change |
|---|---|---|---|---|
| `bits_at`'s short-slice copy out of line, `#[cold]` | `bool_nullable_half/read` | 10.511 ms | 10.252 ms | -2.4% faster |
| | `bool_nullable_sparse/read` | 17.574 ms | 17.314 ms | -1.5% faster |
| | `flba12_nullable_half/read` | 7.677 ms | 7.629 ms | -0.1% `~` |
| Shifted copy from two fresh loads, no carried word | `bool/read` | 703.38 µs | 587.08 µs | -16.5% faster |
| | `bool_nullable_half/read` | 10.254 ms | 10.349 ms | +0.9% `~` |
| | `int32_nullable_half/read` | 3.526 ms | 3.544 ms | +0.3% slower |
| | `int32_dict_nullable_half/read` | 7.134 ms | 7.177 ms | +0.7% `~` |

The inlined copy call in `bits_at` made `spread_bits` spill its pointers every 56 rows (`cargo xtask asm`); out of line it runs once per slice. The shifted copy did not vectorize either way, but without a value carried from word to word it takes 16.5% off the whole required read. A first version counted the ones in a second pass, which cost the validity path 2.7% (`int32_nullable_half`) and 3.7% (`bool_nullable_half`); counting inside the loop removed that.

**Existing entries against `bool-base`** (run `bool-existing`: the final `src/` with the baseline benches restored, since the paired tool requires identical benches; `scan` drift up to 0.5%):

| Entry | Workload | Before | After | Change |
|---|---|---|---|---|
| `int32` | `read` | 981.18 µs | 976.86 µs | -0.2% `~` |
| `int32_small_pages` | `read` | 2.020 ms | 1.911 ms | -5.4% faster |
| `int32_lz4_raw` | `read` | 16.473 ms | 16.329 ms | -0.9% faster |
| `int32_nullable_sparse` | `read` | 5.425 ms | 5.345 ms | -1.5% faster |
| `int32_nullable_half` | `read` | 3.537 ms | 3.542 ms | +0.2% `~` |
| `int32_nullable_dense` | `read` | 8.062 ms | 7.851 ms | -2.6% faster |
| `int64_nullable_half` | `read` | 1.803 ms | 1.802 ms | -0.4% `~` |
| `int32_dict_pow2` | `read` | 3.537 ms | 3.536 ms | -0.0% `~` |
| `int32_dict_pow2` | `read_codes` | 1.401 ms | 1.400 ms | -0.1% `~` |
| `int32_dict_large` | `read` | 10.117 ms | 10.095 ms | -0.2% `~` |
| `int32_dict_large` | `read_codes` | 1.952 ms | 1.957 ms | +0.3% slower |
| `int32_dict_nullable_half` | `read` | 7.152 ms | 7.168 ms | +0.2% slower |
| `int32_dict_nullable_half` | `read_codes` | 6.096 ms | 6.107 ms | +0.2% slower |
| `byte_array_short` | `read` | 9.672 ms | 9.675 ms | +0.1% `~` |
| `byte_array_dict_short` | `read` | 5.840 ms | 5.877 ms | +0.6% slower |
| `byte_array_dict_short` | `read_codes` | 712.12 µs | 712.37 µs | +0.0% `~` |
| `flba16_nullable_half` | `read` | 3.062 ms | 3.054 ms | -0.2% faster |
| `flba12_nullable_half` | `read` | 7.727 ms | 7.720 ms | -0.1% `~` |

The per-step `RowSize` match costs nothing measurable; no entry is more than 0.6% slower than the baseline. `int32_small_pages` is 5.4% faster with no change aimed at it (see "Open: entries bound by per-step work").

### Against `arrow-rs` and the floor

Run `bool-final` (unpaired, full) on the final tree, beside the reference saved on 2026-11-30 (`arrow-rs` 60.2.0 `read_records` into a `Vec<bool>`, one byte per value and no bitmap; `memcpy` of the 8 MiB of output in 1 KiB batches):

| Entry | Workload | Parkay | `arrow-rs` | Speedup | `memcpy` floor |
|---|---|---|---|---|---|
| `bool` | `read` | 587.14 µs (13.31 GiB/s) | 4.661 ms | 7.94x | 131.35 µs |
| `bool` | `read_wide` | 382.34 µs (20.43 GiB/s) | 4.070 ms | 10.64x | |
| `bool_nullable_half` | `read` | 10.360 ms (772 MiB/s) | 16.854 ms | 1.63x | 130.87 µs |
| `bool_nullable_half` | `read_wide` | 9.822 ms | 15.319 ms | 1.56x | |
| `bool_nullable_sparse` | `read` | 17.300 ms (462 MiB/s) | 27.333 ms | 1.58x | 131.45 µs |
| `bool_nullable_sparse` | `read_wide` | 16.940 ms | 26.495 ms | 1.56x | |

- **Required is per-row bound by the step and page loop, not the copy.** 8,192 rows are 1 KiB, so each batch is a few tens of ns of copy beside the same fixed costs an `INT32` batch of 32 KiB pays; `read_wide` (65,536 rows a batch) is 35% faster for that reason. 9 ps a row (4.5x `memcpy` of the output).
- **Nullable rows cost what their levels cost.** At half nulls a row takes 0.15 ns, below `int32_nullable_half`'s 0.21 ns; at 1% nulls 0.26 ns, against 0.32 ns for `int32_nullable_sparse`, and the profile of `bool_nullable_sparse` puts most of the time in walking the levels' many short runs (`BitRleDecoder::next_non_empty_run` 26.4%, plus the inlined walk), the path every nullable type shares. The deposit is no longer the bottleneck.
- **Cost:** the byte table and its builder (about 60 lines), `spread_bits` (about 40), `copy_bits` and the `COUNT_ONES` parameter (about 30), the `RowSize` model (one enum, three `match` arms), and the bit arms in `page.rs`, `framing.rs`, and `reader.rs` (about 120 lines).

## Layout conversions: `INT96` timestamps and byte-array decimals (2026-11-30)

Step 3a's third increment: a chunk whose output form differs from its stored form. `INT96` (12 bytes: nanoseconds of the day, then the Julian day) becomes 8-byte little-endian nanoseconds since the Unix epoch; a decimal in a `FIXED_LEN_BYTE_ARRAY` or a `BYTE_ARRAY` (big-endian two's complement) becomes a little-endian integer of 16 bytes (precision up to 38) or 32 bytes (up to 76), Arrow's `Decimal128` and `Decimal256`.

### Cost sketch (written before the code)

The output is wider than the input for decimals (16 or 32 bytes from `n`) and narrower for `INT96` (8 from 12), so the floor is the larger of reading the stored bytes and writing the output, plus the conversion's arithmetic.

| Stage | Floor | Expected |
|---|---|---|
| `INT96`, required PLAIN | Read 12 and write 8 bytes a row | One 64-bit multiply-add a row. NEON has no 64-bit vector multiply, so the loop is scalar but branch-free: about one row a cycle, near the memory floor for 64 MiB of output. |
| Decimal `FIXED_LEN_BYTE_ARRAY(n)`, required PLAIN | Read `n` and write 16 bytes a row | A byte reversal and a sign extension. Per row, a fixed 16-byte load at the value, a byte swap, and an arithmetic shift by `(16 - n) * 8` sign-extend without a copy of run-time length; the last values of a page, whose load would pass the end of the borrowed bytes, go through a 16-byte stack copy. Compared with a simple per-value loop (a copy of `n` bytes into a sign-filled array, then a reversal), which costs a `memcpy` call per row. |
| Decimal `BYTE_ARRAY`, required PLAIN | The length-prefix walk | The walk is sequential, as for strings, and each value is converted as above at its own length. Slower than the fixed width by the dependent walk; arrow-rs builds a binary array first and converts it in a second pass. |
| Nullable PLAIN | As required, plus the spread | A block of dense values is converted onto the stack and spread with the existing `spread_values::<W>` (`W` = 8, 16, or 32), one `match` a step. The extra copy through an L1-resident block is small beside the conversion. |
| Dictionary | As for a fixed-width dictionary at the output width | The dictionary is converted once at load, so data pages are the existing gather at 8 or 16 bytes (constant widths), and 32 through the run-time-width gather. No per-row conversion. |
| Compressed | Decompression, then the conversion | Never decompressed straight into the output: the stored bytes are not the output. |
| `skip` | Page headers | Unchanged: sizes are checked in the stored form. |

Fixtures: `int96` (required), `int96_nullable_half`, `decimal16` (`FIXED_LEN_BYTE_ARRAY(16)`, precision 38), `decimal16_nullable_half`, `decimal16_dict`, `decimal5` (`FIXED_LEN_BYTE_ARRAY(5)`, precision 11), `decimal5_nullable_half`, `decimal5_dict`, and `decimal_byte_array` (lengths 1 to 16), against arrow-rs (`read_records` plus its own conversion: `Int96::to_nanos`, and big-endian sign extension into `i128` as its array readers do) and `memcpy` of the output.

### What was built

- **Value model.** `ValueForm::{AsStored(StoredForm), Converted(Conversion)}` (`src/column/chunk.rs`), chosen once in `Chunk::new` from the physical and logical type. `Conversion::{Int96ToNanoseconds, DecimalFromFixed { stored_width, output }, DecimalFromByteArray { output }}` (`output: DecimalWidth::{Sixteen, ThirtyTwo}`, by precision 1..=38 or 39..=76). The stored form (`ValueForm::stored_form`) is what framing, size checks, and skips use; the output form is `ValuesLayout::Fixed` (public) and `Decode::Fixed(FixedDecode { output_width, conversion })` inside a read. One decode arm per step: a PLAIN page goes to `decode_plain_converted_rows` (`src/column/conversion.rs`) when `conversion` is set; a dictionary page is read through it once at load, so data pages gather converted entries in the existing fixed-width gather (8 and 16 as constants, 32 at the run-time width).
- **Kernels** (`src/kernel/convert.rs`): `convert_int96_to_nanoseconds` (8 instructions a value, a `madd`; NEON has no 64-bit multiply, so it does not vectorize); `convert_decimals_to_{128,256}` (one fixed 16- or 32-byte load at each value's first byte, byte swap, arithmetic shift by `(output - n) * 8`; the last few values of an input go through a cold stack copy, so borrowed input needs no padding); `convert_byte_array_decimals_to_{128,256}` (the length walk, then the same load and shift; empty is `0`, longer than the output is `DecimalTooWide`).
- **Nulls.** Dense values of a block are converted onto the stack and spread with the existing `spread_values::<W>`; an all-valid block converts straight into its rows.
- **Allocation.** A dictionary's entries are allocated only once its stored bytes are at hand, since a converted entry can be 32 times its stored size.

### Measurements (2026-11-30)

Paired 6-round `--against` runs (`p <= 0.05` sign test, `scan` drift at most 1.5%). Snapshots: `conv-base` (before any `src/` change, with this increment's benches), `conv-overlap` (first complete version, 256-row blocks), `conv-block1024`, `conv-block16k` (final).

**A profile first.** On `conv-overlap`, `int96_nullable_half/read` spent 38.1% in the spread and 37.5% in `convert_plain_values`: the conversion ran in 256-row blocks, about 128 values a call.

| Design | Entry (`read`) | Before | After | Change |
|---|---|---|---|---|
| Block of 1,024 rows (against 256) | `int96_nullable_half` | 3.656 ms | 3.239 ms | -11.4% faster |
| | `decimal5_nullable_half` | 5.115 ms | 4.791 ms | -6.4% faster |
| | `decimal16_nullable_half` | 4.927 ms | 4.791 ms | -2.8% faster |
| Block of 16 KiB (against 1,024 rows) | all three | | | `~` (within 0.5%) |
| Spread while converting, `spread_mapped` over `[u8; 12]` (against the block) | `int96_nullable_half` | 3.228 ms | 5.234 ms | +62.2% slower |
| Simple per-value loop (copy into a sign-filled word, reverse) against the overlapping load | `decimal16` | 3.155 ms | 11.160 ms | +253.5% slower |
| | `decimal5` | 3.175 ms | 14.389 ms | +353.2% slower |
| | `decimal5_nullable_half` | 4.803 ms | 10.210 ms | +112.6% slower |

- **Kept: the overlapping load.** The simple loop pays a `memcpy` call of a run-time length per value; the load and shift costs about 17 instructions and no branch.
- **Kept: one block path, sized 16 KiB** (2,048 rows at 8 bytes, 1,024 at 16, 512 at 32). It measured the same as 1,024 rows and gives every width the same stack.
- **Rejected: spreading while converting.** The 8-row table converts every lane, nulls included, so at half nulls it converts twice the values.
- **Not built: a constant-width 32-byte dictionary gather.** No fixture measures one; the run-time gather copies 32 bytes in one block without a call. Noted at `decode_dict_fixed_rows`.

**Existing entries against `conv-base`** (run `conv-existing`, `scan` drift up to 1.2%):

| Entry | Workload | Before | After | Change |
|---|---|---|---|---|
| `int32` | `read` | 978.16 µs | 985.52 µs | +0.8% slower |
| `int32_small_pages` | `read` | 1.949 ms | 2.044 ms | +4.8% slower |
| `int32_lz4_raw` | `read` | 16.432 ms | 16.334 ms | -0.5% `~` |
| `int32_nullable_sparse` | `read` | 5.358 ms | 5.357 ms | +0.1% `~` |
| `int32_nullable_half` | `read` | 3.557 ms | 3.557 ms | -0.0% `~` |
| `int32_nullable_dense` | `read` | 7.954 ms | 7.878 ms | -1.0% faster |
| `int64_nullable_half` | `read` | 1.807 ms | 1.806 ms | -0.0% `~` |
| `int32_dict_pow2` | `read` | 3.537 ms | 3.543 ms | +0.1% `~` |
| `int32_dict_pow2` | `read_codes` | 1.400 ms | 1.399 ms | -0.1% `~` |
| `int32_dict_large` | `read` | 10.135 ms | 10.152 ms | +0.4% `~` |
| `int32_dict_nullable_half` | `read` | 7.144 ms | 7.162 ms | +0.2% `~` |
| `int32_dict_nullable_half` | `read_codes` | 6.095 ms | 6.105 ms | +0.3% `~` |
| `byte_array_short` | `read` | 9.679 ms | 9.679 ms | -0.0% `~` |
| `byte_array_dict_short` | `read` | 5.858 ms | 5.874 ms | +0.3% `~` |
| `byte_array_dict_short` | `read_codes` | 709.95 µs | 712.68 µs | +0.4% `~` |
| `flba16` | `read` | 923.86 µs | 926.54 µs | +0.3% slower |
| `flba16_nullable_half` | `read` | 3.069 ms | 3.060 ms | -0.3% `~` |
| `flba16_dict` | `read` | 2.933 ms | 2.927 ms | -0.4% `~` |
| `flba12_nullable_half` | `read` | 7.742 ms | 7.740 ms | +0.0% `~` |
| `flba12_dict` | `read` | 18.844 ms | 18.783 ms | -0.4% `~` |
| `bool` | `read` | 591.13 µs | 620.40 µs | +4.9% slower |
| `bool_nullable_half` | `read` | 10.400 ms | 10.393 ms | -0.0% `~` |

**`bool` and `int32_small_pages` are about 5% slower** (open; see below). Both repeated in a second run (`conv-existing2`: `bool/read` +5.7%, `/read_wide` +6.3%, `int32_small_pages/read` +5.1%, `/read_wide` +5.0%, `int32/read` +0.9%). One hypothesis was tested and rejected: computing the stored form once per call instead of once per step in `read_pages` (run `conv-hoist-ab`: +4.8% and +6.1%, unchanged). A profile of `bool/read` puts its time where the previous increment's did (the shifted copy 28.1%, `page_begin` 15.3%, the read loop 13.0%). Every data-bound entry is within 1%.

### Against `arrow-rs` and the floor

Run `conv-final` (unpaired, full) on the final tree, beside the reference saved on 2026-11-30 (`arrow-rs` 60.2.0 `read_records` plus its conversion, which writes dense values without spreading them over null rows; `memcpy` of the output):

| Entry | Workload | Parkay | `arrow-rs` | Speedup | `memcpy` floor |
|---|---|---|---|---|---|
| `int96` | `read` | 2.348 ms (26.62 GiB/s) | 5.844 ms | 2.49x | 881.87 µs |
| `int96_nullable_half` | `read` | 3.235 ms (19.32 GiB/s) | 4.469 ms | 1.38x | 890.04 µs |
| `decimal16` | `read` | 3.104 ms (20.14 GiB/s) | 48.781 ms | 15.72x | 884.28 µs |
| `decimal16_nullable_half` | `read` | 4.750 ms (13.16 GiB/s) | 24.655 ms | 5.19x | 884.39 µs |
| `decimal16_dict` | `read` | 2.938 ms (21.27 GiB/s) | 49.290 ms | 16.78x | 889.96 µs |
| `decimal16_dict` | `read_codes` | 350.95 µs | — | — | |
| `decimal5` | `read` | 3.137 ms (19.92 GiB/s) | 51.488 ms | 16.41x | 886.47 µs |
| `decimal5_nullable_half` | `read` | 4.775 ms (13.09 GiB/s) | 26.042 ms | 5.45x | 881.12 µs |
| `decimal5_dict` | `read` | 2.939 ms (21.27 GiB/s) | 51.966 ms | 17.68x | 884.71 µs |
| `decimal_byte_array` | `read` | 6.293 ms (9.93 GiB/s) | 85.577 ms | 13.60x | 883.19 µs |

- **`INT96` is bound by its multiply**: 0.28 ns a row for 12 bytes in and 8 out, one scalar `madd` each. arrow-rs's dense loop is the same arithmetic over a `Vec<Int96>`, so the margin is smaller than for decimals; at half nulls it also skips the spread Parkay does.
- **Fixed-width decimals run at 0.75 ns a row** whatever the stored width, the same as the 16-byte dictionary gather; arrow-rs pays for a `Vec<FixedLenByteArray>` (one `Bytes` a value) before converting.
- **Dictionaries cost what an unconverted 16-byte dictionary costs** (`flba16_dict` 2.927 ms in `conv-existing`): the conversion runs once per chunk.
- **`BYTE_ARRAY` decimals** are bound by the sequential length walk (1.5 ns a row), as strings are.
- **Cost:** the value model (`ValueForm`, `Conversion`, `DecimalWidth`, `FixedDecode`; about 150 lines with docs), `conversion.rs` (about 170), the kernels (about 230 plus tests), and one dictionary-allocation check.

### Review pass: the value model, flattened

A review after the three increments reshaped what a read carries per step; the sections above describe each increment as it was built, and name types this pass removed.

- **`Decode` is flat.** `Decode::{Fixed(ValueWidth), Converted(Conversion), Bits, Codes, ByteArray}` (`src/column/page.rs`): a conversion is its own variant, not an optional field of a `FixedDecode` (removed), so a step is one `match` and direct decompression is `Decode::Fixed` alone. `RowSize` is removed too: `Decode::values_layout` returns the public `ValuesLayout`, found once per call.
- **Chosen once per chunk.** `ColumnReader::begin` records `Decode::of_values(..)` beside a `ChunkShape` that holds the `StoredForm`; nothing re-derives either per step or per page. (Both have since become one `ChunkPlan`, whose `ValuesDecode` is what `Decode` was: see "`src/column/` cleanup" below.)
- **One page-end size check.** A PLAIN page's left-over bytes are checked in one place for every stored form (`StoredForm::plain_size_read`), where four copies were.
- **PLAIN decoding has its own file.** The PLAIN decoders moved from `page.rs` to `src/column/plain.rs`, beside `conversion.rs`; `page.rs` keeps the page lifecycle and the per-step dispatch.
- **Spread kernels share a signature.** `spread_values`, `spread_values_width`, and `spread_bits` all take a `ValidityWindow`.
- **A compressed dictionary of converted entries is decompressed before its entries are allocated.** A header could claim up to `page_size_max` one-byte decimals over a few stored bytes, and size a 64-fold allocation before any byte was decompressed.

- **A run header of zero ends the values** (`read_run_header`), as arrow-rs and Arrow C++ read it; found by the fuzz target on a mutated dictionary page.

Paired run `review-fix` (`.a` is the pre-review tree `review-base`, `.b` the reviewed tree, 6 rounds, scan drift up to 0.5%), copied from `cargo xtask report review-fix.a review-fix.b`:

| Benchmark | `review-fix.a` | `review-fix.b` | Change | Verdict |
|---|---|---|---|---|
| `bool/read` | 620.35 µs | 617.54 µs | -0.3% | ~ |
| `bool/read_wide` | 405.36 µs | 398.72 µs | -1.5% | faster |
| `decimal16_nullable_half/read` | 4.783 ms | 4.753 ms | -0.2% | ~ |
| `int32/read` | 998.79 µs | 989.67 µs | -0.5% | ~ |
| `int32/skip` | 37.27 µs | 34.87 µs | -6.3% | faster |
| `int32_dict_pow2/read` | 3.571 ms | 3.733 ms | +4.8% | slower |
| `int32_dict_pow2/read_wide` | 3.889 ms | 4.027 ms | +3.6% | slower |
| `int32_dict_pow2/read_codes` | 1.402 ms | 1.407 ms | +0.3% | slower |
| `int32_nullable_half/read` | 3.553 ms | 3.441 ms | -3.4% | faster |
| `int32_nullable_half/read_wide` | 3.439 ms | 3.341 ms | -2.8% | faster |
| `int32_nullable_half/skip` | 37.12 µs | 34.84 µs | -6.5% | faster |
| `int32_small_pages/read` | 2.020 ms | 2.016 ms | -0.4% | ~ |
| `int32_small_pages/read_wide` | 2.308 ms | 2.300 ms | -0.5% | ~ |
| `int96_nullable_half/read` | 3.243 ms | 3.211 ms | -1.4% | faster |
| `int96_nullable_half/read_wide` | 3.063 ms | 3.025 ms | -1.2% | faster |

- **Skips are 6% faster**: a page header is parsed against a `ChunkShape` (now `ChunkPlan`) that holds the stored form, with nothing derived per page.
- **Nullable `INT32` is about 3% faster**, and nullable `INT96` about 1%.
- **The two entries below did not move** (`bool/read` -0.3%, `int32_small_pages/read` -0.4%): the slimmer per-step path does not explain their earlier swings, which stay open.
- **`int32_dict_pow2` materialized reads are 3.6% to 4.8% slower, and not located.** No kernel on its path changed: a profile of the reviewed tree puts 71.1% of the read in `gather_fixed::<4>` and 19.6% in `unpack_groups_u32`, both untouched, with 1.7% in `next_non_empty_run`, where the new zero-header check is. Its codes reads, through the same page loop and RLE decoder, moved 0.3%. The confirming run was not taken: the machine stayed busy (Spotlight indexing) through 15 minutes of retries. It is the first thing to measure when the dictionary path is next touched: `cargo xtask bench --bench column --entry int32_dict_pow2,int32_dict_large,int32_dict_nullable_half --workload read,read_wide,scan --against review-base --save NAME` (the snapshot `review-base` is kept for it).

## Open: entries bound by per-step work (Step 3a)

Two entries whose time is in the per-step and per-page loop, not in their data, moved by about 5% across Step 3a's increments with no change aimed at them and no explanation found:

| Entry (`read`) | `FIXED_LEN_BYTE_ARRAY` increment | `BOOLEAN` increment | Conversions increment |
|---|---|---|---|
| `int32_small_pages` | +4.9% slower | -5.4% faster | +4.8% slower |
| `bool` | — | (new) | +4.9% slower |

Each slower result repeated in a second paired run, and the hypotheses tested are in each increment's section above; none moved them. Profiles put the time where it was before each change (`memmove` of the same 4 KiB pages for `int32_small_pages`; the shifted copy and `page_begin` for `bool`). Every data-bound entry stayed within about 1%, and pages of the writers' default size (`int32`) within 0.9%. Under the measurement rule in `AGENTS.md` (a swing of about 5% that no change targets and no profile diff locates is recorded and left alone), this is left open: if a later change to the page loop is measured, these two entries are the first to look at, and a swing that grows past 5% is profiled then.

Step 3b: across the first two increments `int32_small_pages` was -6.5% (`regress-delta`); the third moved it +5.3% to +10.2% (confirmed, profiled, not located; see "`RLE` booleans, `BIT_PACKED` levels, and V2 repetition bytes"), past the 5% this section leaves alone.

## `BYTE_STREAM_SPLIT` (2026-11-30)

Step 3b's first increment: `BYTE_STREAM_SPLIT` pages for every type that allows them (`INT32`, `INT64`, `FLOAT`, `DOUBLE`, `FIXED_LEN_BYTE_ARRAY` as stored or as decimals), with the plumbing the other encodings of the step share: `TypeEncodings`, `PageError::EncodingNotAllowed`, and one file a value encoding in `src/column/`.

### Cost sketch (written before the code)

A page of `N` values of `W` bytes is `W` streams of `N` bytes; decoding is a transpose. The values take the bytes PLAIN ones do, so the floor is the same copy, plus the shuffle.

| Stage | Floor | Expected |
|---|---|---|
| Required, widths 4 and 8 | `memcpy` of the output | One loop over `[[u8; W]]`, a byte load a stream and a byte store a value; LLVM turns the stores into interleaving stores (`st4`, table shuffles), so near the copy. |
| Required, other widths (`FIXED_LEN_BYTE_ARRAY`) | `memcpy` | A run-time width, a block of values at a time so each stream is read in one pass and the block stays in L1. Several times the copy. |
| Nullable | Levels, plus the spread | Dense values decoded onto the stack a block at a time and spread with the existing `spread_values::<W>`. |
| `skip` | Page headers | The PLAIN cursor in values: an advance. |

Fixtures: `float_split`, `double_split`, `float_split_nullable_half`, `flba16_split`, `flba2_split` (uncompressed, values that do not repeat), against arrow-rs and `memcpy`.

### What was built

- **One cursor shared with PLAIN.** `SplitCursor` (`src/column/byte_stream_split.rs`) counts values consumed; size checks and skips are PLAIN's (`advance_plain_fixed_values`), and the end-of-page check is the one `check_page_end`.
- **Kernels** (`src/kernel/byte_stream_split.rs`): `decode_byte_stream_split::<W>` for widths 2, 4, 8 (the plain per-stream loop) and 16 (two stages: 4-byte words a block at a time, then the words interleaved); `decode_byte_stream_split_width` at a run-time width; `spread_byte_stream_split_width`, which decodes each run of valid rows straight into its rows at a width with no constant kernel.
- **Type legality** chosen once in `Chunk::new` (`TypeEncodings`), and a page in an encoding its type does not allow is `PageError::EncodingNotAllowed`.

### Measurements (2026-11-30)

Run `bss-v1` (unpaired, the first complete version, every width but 4 and 8 at the run-time width), copied from `cargo xtask report bss-v1`:

| Benchmark | `bss-v1` | `arrow-rs` | Speedup |
|---|---|---|---|
| `double_split/read` | 2.597 ms ± 0.1% 24.07 GiB/s | 3.688 ms | 1.42x |
| `flba16_split/read` | 19.842 ms ± 0.1% 3.15 GiB/s | 43.576 ms | 2.20x |
| `flba2_split/read` | 20.410 ms ± 0.0% 3.06 GiB/s | 201.717 ms | 9.88x |
| `float_split/read` | 1.850 ms ± 0.5% 33.78 GiB/s | 2.654 ms | 1.43x |
| `float_split_nullable_half/read` | 4.702 ms ± 0.2% 13.29 GiB/s | 4.596 ms | 0.98x |

Constant widths for the run-time-width entries, paired 6-round runs against `bss-a` (the `bss-v1` tree), copied from `cargo xtask report bss-b.a bss-b.b` and `cargo xtask report bss-c.a bss-c.b`:

| Design | Benchmark | Before | After | Change |
|---|---|---|---|---|
| Constant width 2, plain per-stream loop (`bss-b`) | `flba2_split/read` | 20.496 ms | 1.892 ms | -90.8% faster |
| Constant width 16, two stages (`bss-b`) | `flba16_split/read` | 19.840 ms | 5.214 ms | -73.8% faster |
| Width 8 in two stages too (`bss-b`) | `double_split/read` | 2.672 ms | 5.847 ms | +118.9% slower |
| Width 8 back on the plain loop (`bss-c`) | `double_split/read` | 2.665 ms | 2.700 ms | +0.2% `~` |
| | `flba16_split/read` | 19.903 ms | 5.430 ms | -73.2% faster |

- **Kept: the plain loop at widths 2, 4, and 8.** LLVM turns its byte stores into `st2`, `st4`, and table shuffles with `trn2`.
- **Kept: two stages at width 16**, where the same loop stays scalar: -73.8% against the run-time width.
- **Rejected: two stages at width 8**, +118.9% against the shuffles the plain loop already gets.

### Against `arrow-rs` and the floor

Run `bss-final` (unpaired, the final tree of the increment), copied from `cargo xtask report bss-final`, with the reference's `memcpy` of the output:

| Benchmark | `bss-final` | `arrow-rs` | Speedup | `memcpy` floor |
|---|---|---|---|---|
| `float_split/read` | 2.018 ms ± 0.6% 30.97 GiB/s | 2.654 ms | 1.32x | 897.19 µs |
| `double_split/read` | 3.386 ms ± 2.9% 18.46 GiB/s | 3.688 ms | 1.09x | 886.99 µs |
| `flba16_split/read` | 5.331 ms ± 0.2% 11.72 GiB/s | 43.576 ms | 8.17x | 892.84 µs |
| `flba2_split/read` | 1.984 ms ± 0.2% 31.50 GiB/s | 201.717 ms | 101.67x | 858.16 µs |
| `float_split_nullable_half/read` | 4.974 ms ± 0.6% 12.57 GiB/s | 4.596 ms | 0.92x | 901.40 µs |
| `float_split_nullable_half/read_wide` | 4.729 ms ± 0.3% 13.22 GiB/s | 4.218 ms | 0.89x | |

(`double_split/read` was 2.700 ms in the paired `bss-c` run; the unpaired 3.386 ms carries a ± 2.9% spread and is the noisier figure.)

- **`flba16_split` is about 6 times the copy floor** (5.331 ms against 892.84 µs): the two stages write every byte twice, once as words on the stack.
- **Nullable floats are below arrow-rs** (0.89x to 0.92x). arrow-rs writes the dense values without spreading them over null rows; Parkay's profile put 8.4% of the read in `memset` zeroing the 16 KiB stack block once a step in `decode_dense_blocks`, beside the spread itself. Followed up in Step 3b's third increment (below).
- **Cost:** the cursor and steps (`byte_stream_split.rs`, about 240 lines with tests), the kernels (about 350 with tests), `TypeEncodings` and `EncodingNotAllowed` (about 60).

## `DELTA_BINARY_PACKED` (2026-11-30)

Step 3b's second increment: `DELTA_BINARY_PACKED` `INT32` and `INT64` pages.

### Cost sketch (written before the code)

A value is the one before it plus a block's minimum delta plus its unpacked delta: a bit-unpack (as for dictionary indices, but up to 64 bits) followed by a prefix sum, a serial dependency the copy floor does not have.

| Stage | Floor | Expected |
|---|---|---|
| Unpack | The packed bytes | The existing group unpacking, widened to 64 bits for `INT64`; one width dispatch a run of groups. |
| Prefix sum | One add a value | A loop-carried add: about one value a cycle in a scalar loop, several times the copy floor. |
| Constant miniblocks (width 0) | Writing the output | A fill of an arithmetic sequence; skipped in O(1). |
| Nullable | Levels, plus the spread | Dense values onto the stack a block at a time, spread as conversions do. |
| `skip` | Summing packed deltas | No values written. |

Fixtures: `int32_delta_sorted`, `int64_delta_sorted` (narrow miniblocks), `int32_delta`, `int64_delta` (32- and 64-bit miniblocks), `int32_delta_step`, `int64_delta_step` (width 0), `int64_delta_nullable_half`, against arrow-rs and `memcpy`.

### What was built

- **`DeltaDecoder`** (`src/kernel/delta_binary_packed.rs`): positions, counts, and the last value, `Copy`, so a read stops anywhere; whole groups unpacked a run at a time onto the stack (`unpack_groups_u32`, `unpack_groups_u64`) and summed into the output in the values' own width, wrapping; width-0 miniblocks filled without unpacking and skipped in O(1); a skip sums deltas without writing values.
- **`DeltaCursor`** (`src/column/delta_binary_packed.rs`): the header's value count held to the page's levels when it is prepared and at its last row, where the stream must also end with the section. Errors are `DeltaError` (`ReadError::Delta`).

### Measurements (2026-11-30)

Run `delta-v1` (unpaired, the first complete version), copied from `cargo xtask report delta-v1`:

| Benchmark | `delta-v1` | `arrow-rs` | Speedup |
|---|---|---|---|
| `int32_delta/read` | 8.840 ms ± 0.1% 7.07 GiB/s | 11.308 ms | 1.28x |
| `int32_delta_sorted/read` | 8.961 ms ± 0.1% 6.97 GiB/s | 11.330 ms | 1.26x |
| `int32_delta_step/read` | 1.981 ms ± 0.0% 31.55 GiB/s | 6.510 ms | 3.29x |
| `int64_delta/read` | 5.501 ms ± 0.0% 11.36 GiB/s | 6.511 ms | 1.18x |
| `int64_delta_nullable_half/read` | 4.854 ms ± 0.1% 12.88 GiB/s | 4.532 ms | 0.93x |
| `int64_delta_sorted/read` | 5.547 ms ± 0.1% 11.27 GiB/s | 5.704 ms | 1.03x |
| `int64_delta_step/read` | 1.281 ms ± 0.1% 48.79 GiB/s | 3.827 ms | 2.99x |

**A profile first.** On `delta-v1`, 82% of a read was the summing loop, which carried two `udiv`s (finding a miniblock's place) and a `memset` of the unpack buffer a miniblock.

Two changes, each a paired 6-round run, copied from `cargo xtask report ab-overhead.a ab-overhead.b` (the per-miniblock overhead removed: no division, no zeroing) and `cargo xtask report ab-blocked.a ab-blocked.b` (the prefix sum blocked: each 8-value group's partial sums are taken apart from the running value, so the chain from one value to the next is one add a group rather than one a value):

| Benchmark | Before overhead fix | After | Change | After blocked sum | Change |
|---|---|---|---|---|---|
| `int32_delta/read` | 8.948 ms | 7.271 ms | -18.7% faster | 6.722 ms | -7.5% faster |
| `int32_delta_sorted/read` | 9.018 ms | 7.193 ms | -19.6% faster | 6.834 ms | -5.0% faster |
| `int32_delta_step/read` | 1.985 ms | 2.001 ms | +0.9% slower | 2.123 ms | +6.1% slower |
| `int64_delta/read` | 5.486 ms | 3.692 ms | -32.6% faster | 2.881 ms | -21.9% faster |
| `int64_delta_nullable_half/read` | 4.851 ms | 3.957 ms | -18.5% faster | 3.500 ms | -11.3% faster |
| `int64_delta_sorted/read` | 5.548 ms | 3.674 ms | -33.7% faster | 2.639 ms | -28.2% faster |
| `int64_delta_step/read` | 1.290 ms | 1.296 ms | +0.6% `~` | 1.336 ms | +3.4% slower |

(The "after" of the first run and the "before" of the second are separate paired measurements of the same tree.) The step entries take the width-0 fill, which neither change touched; see the confirming run in the third increment's section below.

**Existing entries** against `delta-base` (run `regress-delta`, shared entries only, `scan` drift up to 2.1%), copied from `cargo xtask report regress-delta.a regress-delta.b`: every compared entry `~` (`bool`, `byte_array_short`, `float_split`, `int32`, `int32_dict_large`, `int32_dict_nullable_half`, `int32_dict_pow2`, `int32_nullable_half`, `int64_nullable_half`, all within -2.9% to +1.3%) except `int32_small_pages/read`, 2.080 ms to 1.947 ms, -6.5% faster, with no change aimed at it (see "Open: entries bound by per-step work").

### Against `arrow-rs` and the floor

The final tree of the increment (`ab-blocked.b`), with the reference's `memcpy` of the output:

| Benchmark | Parkay | `arrow-rs` | Speedup | `memcpy` floor |
|---|---|---|---|---|
| `int32_delta/read` | 6.722 ms ± 0.2% 9.30 GiB/s | 11.308 ms | 1.68x | 1.008 ms |
| `int32_delta_sorted/read` | 6.834 ms ± 0.3% 9.15 GiB/s | 11.330 ms | 1.66x | 966.14 µs |
| `int32_delta_step/read` | 2.123 ms ± 1.0% 29.44 GiB/s | 6.510 ms | 3.07x | 1.139 ms |
| `int64_delta/read` | 2.881 ms ± 0.9% 21.69 GiB/s | 6.511 ms | 2.26x | 887.69 µs |
| `int64_delta_nullable_half/read` | 3.500 ms ± 0.3% 17.86 GiB/s | 4.532 ms | 1.29x | 894.55 µs |
| `int64_delta_sorted/read` | 2.639 ms ± 0.1% 23.69 GiB/s | 5.704 ms | 2.16x | 913.04 µs |
| `int64_delta_step/read` | 1.336 ms ± 0.4% 46.78 GiB/s | 3.827 ms | 2.86x | 893.85 µs |

- **1.29x to 3.07x arrow-rs.** `INT32` is about 6.7 times the copy floor (the same work a value as `INT64` over half the bytes), `INT64` about 3 times.
- **Not taken: a fused unpack-and-sum per bit width** (about 100 monomorphized functions, 0 to 64 bits for two value widths), which would never write the deltas. It is the next step if delta columns turn out to bound real reads, and needs sign-off under `AGENTS.md`'s complexity rule.
- **Cost:** the decoder (about 670 lines with docs), its tests and test generator (about 760), 64-bit group unpacking (about 190), and the cursor (about 200 with tests).

## `RLE` booleans, `BIT_PACKED` levels, and V2 repetition bytes (2026-12-01)

Step 3b's third increment: `RLE` `BOOLEAN` values (arrow-rs's default for booleans in version 2 pages), the deprecated `BIT_PACKED` definition levels of version 1 pages, and version 2 pages of flat columns that store repetition-level bytes. `src/column/page.rs` was split along the seam between preparing a page and decoding it (`prepare.rs`), a pure move.

### Cost sketch (written before the code)

The values are a hybrid stream of bit width 1, which the definition-level decoder already turns into an Arrow bitmap: a bit-packed group is the output's bits, copied with a shift; a repeated run is a fill.

| Stage | Floor | Expected |
|---|---|---|
| Required, random bits | `memcpy` of the output | Bit-packed runs of up to 504 values (arrow-rs's 63 groups), each one shifted copy, plus a run header every 63 bytes: close to PLAIN `bool`'s shifted copy. |
| Required, long runs | Writing the output | Fills, a word at a time; faster than PLAIN, which copies bits it could fill. |
| Nullable | Levels, plus the deposit | The step's dense bits decoded onto the stack (256 bytes zeroed a step) and deposited with `spread_bits`, as PLAIN booleans are: about `bool_nullable_half`. |
| `skip` | Page headers | Unchanged; the decoder catches up by walking runs without writing. |
| `BIT_PACKED` levels | — | No writer emits them: one copy of the page into the scratch and a bit reversal of its level bytes, then the existing levels path. Not measured. |
| V2 repetition bytes | — | An offset in the page's layout. Not measured. |

Fixtures: `bool_rle` (required random bits, all bit-packed), `bool_rle_runs` (required runs of 1 to 256 values), `bool_rle_nullable_half` (random bits, ~50% nulls), in version 2 pages of 20,020 rows as `bool`'s, against arrow-rs, `memcpy`, and PLAIN `bool` / `bool_nullable_half`.

### What was built

- **One decoder for levels and values.** `BitRleDecoder::decode_validity` and `skip_validity` became `decode_bits` and `skip_bits`; the same 1-bit walk (with its fused popcount) decodes `RLE` values straight into the values bitmap at the batch's bit. `BitRleDecoder::size_read` gives the bytes up to the end of the current run, for the end-of-page check.
- **`RleBooleanCursor`** (`src/column/rle_boolean.rs`): the 4-byte length checked to be the rest of the section, the step (required straight into the bitmap; with nulls, a 256-byte block of dense bits on the stack, then `spread_bits`), the skip, and the end-of-page check (the run of the last value ends the stream).
- **`BIT_PACKED` levels**: `PageFormat::V1BitPackedNullable`, framed by `frame_v1_bit_packed_body`, prepared by copying the page into the scratch and reversing its level bytes (`PendingPage::prepare_v1_bit_packed`), then classified by a popcount (`BitRleDecoder::classify_bit_packed`) into the usual `PageLevels`.
- **V2 repetition bytes**: `PageFormat::V2Nullable { rep_levels_size, def_levels_size }`; the definition levels start after them. As first built a required page took them too (`PageFormat::Required { rep_levels_size }`); the review pass below took that back.

### Measurements (2026-12-01)

Run `rle-final` (unpaired, the tree before the one kernel change kept below), copied from `cargo xtask report rle-final`, beside the reference saved on 2026-12-01 (`arrow-rs` 60.2.0 `read_records` into a `Vec<bool>`) and its `memcpy` of the output:

| Benchmark | `rle-final` | `arrow-rs` | Speedup | `memcpy` floor |
|---|---|---|---|---|
| `bool/read` (PLAIN) | 664.58 µs ± 0.2% 11.76 GiB/s | 4.347 ms | 6.54x | 125.96 µs |
| `bool/read_wide` (PLAIN) | 426.60 µs ± 0.1% 18.31 GiB/s | 3.803 ms | 8.92x | |
| `bool_rle/read` | 3.401 ms ± 0.1% 2.30 GiB/s | 8.813 ms | 2.59x | 131.90 µs |
| `bool_rle/read_wide` | 3.050 ms ± 0.1% 2.56 GiB/s | 7.905 ms | 2.59x | |
| `bool_rle_runs/read` | 4.829 ms ± 0.1% 1.62 GiB/s | 8.800 ms | 1.82x | 130.68 µs |
| `bool_rle_runs/read_wide` | 4.599 ms ± 0.1% 1.70 GiB/s | 8.702 ms | 1.89x | |
| `bool_nullable_half/read` (PLAIN) | 10.058 ms ± 0.2% 795 MiB/s | 16.457 ms | 1.64x | 127.46 µs |
| `bool_rle_nullable_half/read` | 12.992 ms ± 0.0% 616 MiB/s | 18.969 ms | 1.46x | 130.53 µs |
| `bool_rle_nullable_half/read_wide` | 12.570 ms ± 0.1% 636 MiB/s | 17.412 ms | 1.39x | |

**Profiles** (`cargo xtask profile --breakdown`): `bool_rle/read` spends 53.3% in the shifted copy of bit-packed runs (`push_bits_streaming::<true>`), 22.5% in the inlined run walk (`decode_bits`), and 12.1% reading run headers (`next_non_empty_run`): arrow-rs writes random bits as bit-packed runs of at most 63 groups (504 values, 63 bytes), so each run pays the copy's setup, about 25 ns a run. `bool_rle_runs/read` spends 35.2% reading run headers, 30.6% in the walk, and 25.5% in `memset`, which LLVM makes of the fill of a repeated run's whole words. `bool_rle_nullable_half/read` spends 47.0% in `spread_bits`, the deposit PLAIN booleans share, and 24.4% in the copy of bit-packed runs.

Two changes to the shared `BitWriter`, each a paired 6-round run against `rle-v1` (the tree of `rle-final`), copied from `cargo xtask report rle-remainder.a rle-remainder.b` and `cargo xtask report rle-stores.a rle-stores.b`:

| Change | Benchmark (`read`) | Before | After | Change |
|---|---|---|---|---|
| A span's last 0 to 7 bytes pushed as one word, not one push a byte (`rle-remainder`) | `bool_rle` | 3.391 ms | 3.350 ms | -1.4% faster |
| | `bool_rle_nullable_half` | 12.989 ms | 12.906 ms | -0.7% faster |
| | `bool_nullable_half` | 10.032 ms | 9.975 ms | -0.6% faster |
| | `bool_rle_runs`, `bool`, `int32_nullable_half`, `int32_nullable_sparse` | | | `~` |
| Up to four word stores behind branches in place of the `memset` (`rle-stores`) | `bool_rle_runs` | 4.882 ms | 5.325 ms | +8.7% slower |
| | `int32_nullable_dense` | 6.836 ms | 7.295 ms | +6.7% slower |
| | `int32_nullable_sparse` | 4.836 ms | 4.977 ms | +3.0% slower |
| | `bool_nullable_sparse` | 15.424 ms | 15.834 ms | +2.6% slower |

- **Kept: the remainder as one word** (about 10 lines), a small win on every bit-packed span, levels too.
- **Rejected: explicit stores for short fills.** The branches on random run lengths mispredict where `memset`'s do not; recorded at `write_repeated_words`.
- **Not taken: an inline word-at-a-time copy for spans of up to a few hundred bits.** Required `RLE` booleans are 5 times PLAIN's time (3.4 ms against 0.66 ms for 8 MiB of output), bound by per-run cost, and already 2.6 times arrow-rs. A boolean column is one bit a row, a small share of a table's read, so the next step waits for a profile of a real table that shows it.
- **`RLE` with nulls costs what PLAIN with nulls costs, plus the runs** (13.0 ms against 10.1 ms): the levels and the deposit dominate both.
- **Cost:** `rle_boolean.rs` (about 200 lines with tests), the kernel additions (`classify_bit_packed`, `size_read`, about 40), the framing and preparing of `BIT_PACKED` levels and repetition bytes (about 120), and the dispatch arms (about 30).

### Loose ends of the earlier increments

**The delta step entries (`int32_delta_step`, `int64_delta_step`).** A confirming paired run of the tree before the blocked prefix sum (`delta-v2`) against this increment's tree, copied from `cargo xtask report delta-step-confirm.a delta-step-confirm.b`: `int32_delta_step/read` 1.992 ms to 2.177 ms (+9.1% slower), `/read_wide` +9.7%; `int64_delta_step/read` 1.275 ms to 1.347 ms (+5.3% slower), `/read_wide` +2.8%. Of that, this increment's own share is small (`regress-rle`, below: +2.4% and +1.4%). A profile of `int32_delta_step/read` puts 87.1% in `DeltaDecoder::decode`, with the width-0 fill inlined into it, so the profile does not separate the fill from the rest. One cheap fix was tried and rejected: filling a constant miniblock a group of 8 at a time from precomputed multiples (as the blocked sum does) made `int32_delta_step/read` +271.9% and `int64_delta_step/read` +42.1% slower against `delta-v2` (run `delta-step-fill`): LLVM already vectorizes the one-add-a-value fill as an induction, and the rewrite defeated that. Left as it is: the step entries are 2.8 to 3.0 times arrow-rs, and the blocked sum that moved them took 5% to 28% off every entry with data. If the fill matters, compare the assembly of `DeltaDecoder::decode` before and after the blocked sum (`cargo xtask asm`).

**Nullable `BYTE_STREAM_SPLIT` floats and the stack block.** A 4 KiB block in place of 16 KiB in `decode_dense_blocks` (a quarter of the zeroing a step), paired against `rle-base`, copied from `cargo xtask report block4k.a block4k.b`:

| Benchmark | `block4k.a` (16 KiB) | `block4k.b` (4 KiB) | Change |
|---|---|---|---|
| `float_split_nullable_half/read` | 4.699 ms | 4.524 ms | -3.8% faster |
| `float_split_nullable_half/read_wide` | 4.478 ms | 5.063 ms | +13.3% slower |
| `int64_delta_nullable_half/read` | 3.465 ms | 4.022 ms | +16.0% slower |
| `int64_delta_nullable_half/read_wide` | 3.343 ms | 4.319 ms | +29.2% slower |
| `int96_nullable_half/read` | 3.165 ms | 3.254 ms | +3.0% slower |
| `int96_nullable_half/read_wide` | 3.005 ms | 3.378 ms | +12.5% slower |
| `decimal16_nullable_half/read` | 4.721 ms | 4.862 ms | +3.2% slower |
| `decimal16_nullable_half/read_wide` | 4.616 ms | 4.775 ms | +3.7% slower |

Rejected: four times as many blocks a step cost more than the zeroing saved, everywhere but the one entry. The 16 KiB block stays, and the `// Note:` at `decode_dense_blocks` records the result and the remaining options (a reader-owned staging buffer, or a forward spread in place). Nullable split floats stay at 0.92x to 0.98x arrow-rs, which skips the spread.

**Existing entries against `rle-base`** (run `regress-rle`, this increment's tree with the 16 KiB block, before the `BitWriter` remainder change; shared entries only; `scan` drift up to 0.3%), copied from `cargo xtask report regress-rle.a regress-rle.b`:

| Benchmark | `regress-rle.a` | `regress-rle.b` | Change |
|---|---|---|---|
| `bool/read` | 684.94 µs | 675.82 µs | -1.4% `~` |
| `bool/read_wide` | 462.91 µs | 447.73 µs | -3.2% faster |
| `bool_nullable_half/read` | 10.021 ms | 10.052 ms | +0.3% `~` |
| `bool_nullable_sparse/read` | 15.378 ms | 15.446 ms | +0.4% slower |
| `byte_array_short/read` | 9.686 ms | 9.692 ms | +0.1% `~` |
| `decimal16_nullable_half/read` | 4.714 ms | 4.738 ms | +0.5% `~` |
| `float_split/read` | 1.987 ms | 1.985 ms | -0.1% `~` |
| `float_split_nullable_half/read` | 4.680 ms | 4.671 ms | -0.3% `~` |
| `int32/read` | 1.003 ms | 1.002 ms | -0.1% `~` |
| `int32_delta_step/read` | 2.126 ms | 2.176 ms | +2.4% slower |
| `int32_dict_pow2/read` | 3.736 ms | 3.750 ms | +0.4% slower |
| `int32_nullable_half/read` | 3.444 ms | 3.454 ms | +0.4% `~` |
| `int32_small_pages/read` | 2.106 ms | 2.214 ms | +5.3% slower |
| `int32_small_pages/read_wide` | 2.355 ms | 2.577 ms | +8.7% slower |
| `int64_delta/read` | 2.891 ms | 2.901 ms | +0.4% slower |
| `int64_delta_nullable_half/read` | 3.451 ms | 3.462 ms | +0.3% `~` |
| `int64_delta_step/read` | 1.340 ms | 1.359 ms | +1.4% slower |
| `int96_nullable_half/read` | 3.193 ms | 3.191 ms | -0.1% `~` |

- **`int32_small_pages` is slower, confirmed** (run `small-pages-confirm`: `/read` 1.950 ms to 2.150 ms, +10.2%; `/read_wide` +9.3%; `int32/read` +1.0% `~`). Its 4 KiB pages make it the entry most bound by the per-page path, which this increment touched (the V1 and V2 arms of `parse_page_header`, a field on `PageFormat::Required` that the stored-values check in `ActivePage::new` matches, and a larger `PageFormat`). The profile (`sp-now`) has the same shape as before (51.5% `memmove`, 28.9% `page_begin` with the header parse inlined), so it does not locate the cost. Open: see "Open: entries bound by per-step work"; at about 10% it is past the 5% that rule leaves alone, and is the first thing to look at in a review of this increment.
- Every data-bound entry is within 0.5%.

### Review pass: one resolution of a page's encoding (2026-12-01)

A review of the three increments found the per-step dispatch split three ways: `decode_step_values` matched what the read writes against the page's encoding, the bit and byte-array arms matched the encoding again, and the split and delta cursors matched what the read writes again. About a dozen arms returned errors for pairs that `parse_page_header` had already turned away, with three `not_allowed` helpers and two unit tests that existed only for them.

What changed, with no change to what is read:

- **A page's encoding is resolved once, in `parse_page_header`**, against what the chunk's values are read as (`ValuesDecode`): `PageEncoding::Dictionary(DictionaryValues)`, `ByteStreamSplit(SplitValues)`, `DeltaBinaryPacked(DeltaValueType)`, `RleBoolean`. A pair the format does not allow is `PageError::EncodingNotAllowed` there and has no representation past it, so `decode_step_values` is one `match` on the page's encoding and each encoding's step has no arm for values it cannot hold. A dictionary-encoded data page in a `BOOLEAN` chunk is now `EncodingNotAllowed` from its header, where it was `DictionaryMissing`.
- **`TypeEncodings` is gone.** The values settle every encoding but `DELTA_BINARY_PACKED`; the chunk carries one fact for it (`Chunk::delta_binary_packed`).
- **`Decode` is the chunk's `ValuesDecode` plus the codes a read asked for**, so a PLAIN step (the dictionary page among them) is never handed codes.
- **The three cursors have one shape** (`begin` or `new`, `decode_step`, `skip`, `check_page_end`), and the PLAIN and dictionary steps moved to `plain.rs` and `dictionary.rs` as `decode_plain_step` and `decode_dictionary_step`. The block-and-spread drivers, for fixed-width values and for bits, are in `dense_blocks.rs`.
- **`check_values_size` no longer pre-checks delta and `RLE` streams**; each cursor's `begin` is the one place. A required delta page too short for its header is now `DeltaError::UnexpectedEof` from the read that prepares it.
- **A required column's V2 page must again store no level bytes.** Only a nullable column's page is known to store repetition bytes (`rle_boolean_encoding.parquet`), and `PageFormat::Required` is fieldless again, as before Step 3b.
- **`write_repeated_words` is one `fill`**: its short-run loop compiled to the same `memset`.

Paired against the tree before the pass (`review-base`), `/read`, copied from `cargo xtask report review-dispatch.a review-dispatch.b`:

| Entry | Before | After | Change |
|---|---|---|---|
| `bool/read` | 665.32 µs | 687.71 µs | +3.5% slower |
| `bool_rle/read` | 3.350 ms | 3.358 ms | +0.3% `~` |
| `bool_rle_nullable_half/read` | 12.907 ms | 12.841 ms | -0.5% `~` |
| `byte_array_dict_short/read` | 5.851 ms | 5.856 ms | +0.2% `~` |
| `byte_array_short/read` | 9.680 ms | 9.703 ms | +0.2% slower |
| `decimal16_nullable_half/read` | 4.750 ms | 4.756 ms | +0.4% `~` |
| `flba16_split/read` | 5.171 ms | 5.101 ms | -1.3% `~` |
| `float_split/read` | 1.963 ms | 1.957 ms | -0.1% `~` |
| `float_split_nullable_half/read` | 4.688 ms | 4.701 ms | +0.1% `~` |
| `int32/read` | 991.82 µs | 1.001 ms | +0.9% slower |
| `int32_delta_step/read` | 2.173 ms | 2.157 ms | -0.5% `~` |
| `int32_dict_pow2/read` | 3.746 ms | 3.738 ms | -0.2% `~` |
| `int32_nullable_half/read` | 3.436 ms | 3.437 ms | +0.1% `~` |
| `int32_small_pages/read` | 2.113 ms | 2.180 ms | +3.1% slower |
| `int64_delta/read` | 2.907 ms | 2.898 ms | -0.3% `~` |
| `int64_delta_nullable_half/read` | 3.470 ms | 3.491 ms | +0.5% slower |

- **Three PLAIN entries are slower by a few percent.** A confirming run with `#[inline]` on `decode_plain_step` (`review-inline`) gave `bool/read` +3.3%, `int32/read` +0.7%, and `int32_small_pages/read` +1.7%. On `bool` that is about 20 µs over some 65,000 decode steps, a third of a nanosecond a step: the scale of code placement, not of added work. Recorded and left, under the 5% rule.
- **The `int32_small_pages` slowdown of the third increment is not located.** Making `PageFormat::Required` fieldless again, the field the note above suspected, did not bring it back; the entry stayed where the increment left it. It remains open, with the note in "Open: entries bound by per-step work".
- **Cost:** `src/column/` went from 5,381 lines to 5,334 for the same behaviour: the unreachable arms, helpers, and their tests are gone, and one new file (`dense_blocks.rs`, 105 lines) holds what `conversion.rs` and `rle_boolean.rs` each held of the drivers.

## `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY` (2026-12-01)

Step 3c adds the two delta byte-array encodings in two increments: `DELTA_LENGTH_BYTE_ARRAY` (`BYTE_ARRAY`, as strings/binary or decimals) and `DELTA_BYTE_ARRAY` (`BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY`, as stored or as decimals).

### Cost sketch (written before the code)

| Encoding / Stage | Floor | Expected |
|---|---|---|
| `DELTA_LENGTH_BYTE_ARRAY`, long strings | `memcpy` of the output | Lengths are a tiny `INT32` `DELTA_BINARY_PACKED` stream and payload bytes are already contiguous: one bulk `copy_from_slice`, near the copy floor. |
| `DELTA_LENGTH_BYTE_ARRAY`, short strings | `memcpy` + length decode + prefix sum | No per-value length walk as in PLAIN: decoding lengths in bulk, running a prefix sum into offsets, and copying the contiguous payload in one shot should beat PLAIN `byte_array_short`. |
| `DELTA_LENGTH_BYTE_ARRAY`, UTF-8 | Decode + `simdutf8` over the payload | One `simdutf8` call over the contiguous payload slice plus one continuation-byte check per string boundary (not per-value UTF-8 calls). |
| `DELTA_LENGTH_BYTE_ARRAY`, decimals | Length decode + decimal conversion | Decode lengths in stack blocks and convert each value straight from the payload slice without copying bytes. |
| `DELTA_BYTE_ARRAY`, `BYTE_ARRAY` | Reconstructing each value (prefix + suffix) | Inherently serial per value (each prefix comes from the previous non-null value), so well below the copy floor; keeping prefixes in `output.values` with 32-byte block copies avoids a per-value heap/scratch round trip. |
| `DELTA_BYTE_ARRAY`, `FIXED_LEN_BYTE_ARRAY(16)` | 16-byte prefix/suffix combine per value | Fixed width lets each value be combined in registers (`u128` mask/blend) once the block's `prefix + suffix == 16` check passes. |
| `skip` | Stepping over lengths without copying output | `DELTA_LENGTH_BYTE_ARRAY` sums lengths to advance the payload cursor; `DELTA_BYTE_ARRAY` walks skipped suffix lengths backwards to reconstruct only the last skipped value into the reader's previous-value buffer. |

Fixtures: `byte_array_delta_length_short`, `byte_array_delta_length_long`, `byte_array_delta_length_utf8`, `byte_array_delta_length_nullable_half`, `decimal_byte_array_delta_length`, `byte_array_delta_prefix_short`, `byte_array_delta_prefix_long`, `byte_array_delta_prefix_nullable_half`, and `flba16_delta_prefix` (all uncompressed, 64 MiB of output), against `arrow-rs` and `memcpy`.

### What was built

- **Stream-end scan without unpacking.** `DeltaDecoder::end_offset` (`src/kernel/delta_binary_packed.rs`) steps across miniblock bit widths to locate where the concatenated payload (or the suffix-lengths stream and payload) starts when a page is prepared, with no allocation and no upfront delta unpacking.
- **`DELTA_LENGTH_BYTE_ARRAY`** (`DeltaLengthByteArrayDecoder` in `src/kernel/delta_length_byte_array.rs`, `src/column/delta_length_byte_array.rs`): byte-array reads decode 1,024 lengths at a time straight into the caller's offsets, check them non-negative, turn them into offsets with an 8-lane tree prefix sum (`prefix_sum_offsets_in_place`), and copy the step's value bytes in one `copy_from_slice` (going back to the last whole row that fits on `Stopped::OutputFull`). Decimals and skips decode lengths in 512-entry stack blocks.
- **`DELTA_BYTE_ARRAY`** (`DeltaByteArrayDecoder` in `src/kernel/delta_byte_array/`, `src/column/delta_byte_array.rs`): decodes prefix and suffix lengths in 512-value stack blocks, and is handed the value before its first in a `Vec<u8>` the reader owns (`DeltaByteArrayState`), across batches, `OutputFull` pauses, and skips inside a page. Byte-array reads copy prefixes from the preceding value already in `output.values` with 32-byte fixed-block copies (`copy_prefix_within` + `copy_plain_value`). 16-byte `FIXED_LEN_BYTE_ARRAY` values are checked `prefix + suffix == 16` a block at a time and blended branchlessly in a `u128` register (`rebuild_fixed_16`). A skip checks its values front to back and rebuilds only the last, back to front.

### Measurements and tuning (2026-12-01)

#### Increment 1 (`DELTA_LENGTH_BYTE_ARRAY`): direct decode into offsets + 8-lane tree prefix sum

The first implementation (`step3c-inc1-v1`) decoded lengths into a 256-entry stack buffer and ran a scalar prefix-sum loop copying offsets out. Decoding 1,024-value chunks straight into the caller's offsets slice and turning them into offsets in place with an 8-lane tree prefix sum (`prefix_sum_offsets_in_place`), plus 512-entry blocks for skips/decimals, won across every entry. Paired 6-round run against `step3c-inc1-v1` (scan drift up to 0.1%), copied from `cargo xtask report step3c-inc1-v2.a step3c-inc1-v2.b`:

| Benchmark (`read`) | `step3c-inc1-v2.a` | `step3c-inc1-v2.b` | Change | Verdict |
|---|---|---|---|---|
| `byte_array_delta_length_long` | 1.296 ms | 1.193 ms | -8.1% | faster |
| `byte_array_delta_length_short` | 7.097 ms | 5.296 ms | -25.4% | faster |
| `byte_array_delta_length_utf8` | 5.350 ms | 4.090 ms | -23.6% | faster |
| `byte_array_delta_length_nullable_half` | 11.661 ms | 9.621 ms | -17.5% | faster |
| `decimal_byte_array_delta_length` | 7.909 ms | 7.193 ms | -9.0% | faster |

#### Increment 2 (`DELTA_BYTE_ARRAY`): `FLBA16` fast-path fix + `u128` blend (kept); `BYTE_ARRAY` `u128` blend (rejected)

Profiling the first `DELTA_BYTE_ARRAY` tree (`step3c-inc2-v1`) on `flba16_delta_prefix/read` (36.086 ms) showed 80.4% of samples in the cold `#[inline(never)]` path (`_platform_memmove` + `decode_fixed_block_checked`): the block validator's `bad |= p | s; bad == 0` guard accidentally required all lengths to be zero, sending 100% of blocks to the cold path. Fixing the guard to `sign_or >= 0 && mismatch == 0` and adding branchless `u128` register blending (`blend_prefix_16`) for 16-byte fixed values cut `flba16_delta_prefix/read` by **-71.1%**. The two changes were measured together, so the blend's own share, against the fixed guard with the generic 32-byte block copies, is not known.

We also tested applying `blend_prefix_16` to variable-width `BYTE_ARRAY` behind `if total_usize > 16` (`step3c-inc2-v2`). On 8..=24B short strings that branch is ~50/50 unpredictable and mispredictions regressed every `BYTE_ARRAY` entry (+18.0% to +73.9%), so we reverted `decode_byte_array_block_fast` to the branch-predicted 32-byte block copies (`step3c-inc2-v3`). Paired 6-round runs against `step3c-inc2-v1`, copied from `cargo xtask report step3c-inc2-v2.a step3c-inc2-v2.b` and `cargo xtask report step3c-inc2-v3.a step3c-inc2-v3.b`:

| Design | Benchmark (`read`) | Before | After | Change | Verdict |
|---|---|---|---|---|---|
| `FLBA16` fix + `u128` blend **and** `BYTE_ARRAY` `u128` blend (`step3c-inc2-v2`, **rejected**) | `byte_array_delta_prefix_long` | 5.922 ms | 6.990 ms | +18.0% | slower |
| | `byte_array_delta_prefix_short` | 13.752 ms | 23.909 ms | +73.9% | slower |
| | `byte_array_delta_prefix_nullable_half` | 16.536 ms | 26.955 ms | +63.0% | slower |
| | `flba16_delta_prefix` | 36.035 ms | 10.393 ms | -71.2% | faster |
| `FLBA16` fix + `u128` blend **only** (`step3c-inc2-v3`, **kept**) | `byte_array_delta_prefix_long` | 5.922 ms | 5.977 ms | +0.8% | `~` |
| | `byte_array_delta_prefix_short` | 13.738 ms | 13.772 ms | +0.2% | `~` |
| | `byte_array_delta_prefix_nullable_half` | 16.584 ms | 16.626 ms | +0.0% | `~` |
| | `flba16_delta_prefix` | 36.086 ms | 10.422 ms | -71.1% | faster |

### Against `arrow-rs` and the floor

Run `step3c-final` (unpaired, full, tree `19efe9b862`), copied from `cargo xtask report step3c-final`, beside the reference saved on 2026-12-01 (`arrow-rs` 60.2.0 `read_records` plus its decimal conversion, and `memcpy` of the output):

| Benchmark | `step3c-final` | `arrow-rs` | Speedup | `memcpy` floor |
|---|---|---|---|---|
| `byte_array_delta_length_long/read` | 1.226 ms ± 0.1% 50.99 GiB/s | 2.987 ms | 2.44x | 909.52 µs |
| `byte_array_delta_length_long/read_wide` | 1.196 ms ± 0.1% 52.24 GiB/s | 2.983 ms | 2.49x | |
| `byte_array_delta_length_long/read_utf8` | 1.904 ms ± 0.1% 32.82 GiB/s | — | — | |
| `byte_array_delta_length_short/read` | 5.352 ms ± 0.1% 11.68 GiB/s | 45.768 ms | 8.55x | 901.34 µs |
| `byte_array_delta_length_short/read_wide` | 5.364 ms ± 0.1% 11.65 GiB/s | 47.436 ms | 8.84x | |
| `byte_array_delta_length_short/read_utf8` | 6.774 ms ± 0.1% 9.23 GiB/s | — | — | |
| `byte_array_delta_length_utf8/read` | 4.122 ms ± 0.3% 15.16 GiB/s | 29.020 ms | 7.04x | 894.82 µs |
| `byte_array_delta_length_utf8/read_utf8` | 11.351 ms ± 0.6% 5.51 GiB/s | — | — | |
| `byte_array_delta_length_nullable_half/read` | 9.758 ms ± 0.1% 6.40 GiB/s | 48.575 ms | 4.98x | 879.34 µs |
| `byte_array_delta_length_nullable_half/read_wide` | 9.807 ms ± 0.1% 6.37 GiB/s | 50.023 ms | 5.10x | |
| `decimal_byte_array_delta_length/read` | 7.226 ms ± 0.1% 8.65 GiB/s | 74.637 ms | 10.33x | 969.89 µs |
| `decimal_byte_array_delta_length/read_wide` | 7.196 ms ± 0.1% 8.69 GiB/s | 77.359 ms | 10.75x | |
| `byte_array_delta_prefix_long/read` | 5.986 ms ± 0.1% 10.44 GiB/s | 28.066 ms | 4.69x | 890.58 µs |
| `byte_array_delta_prefix_long/read_utf8` | 6.628 ms ± 0.1% 9.43 GiB/s | — | — | |
| `byte_array_delta_prefix_short/read` | 13.800 ms ± 0.1% 4.53 GiB/s | 241.254 ms | 17.48x | 883.77 µs |
| `byte_array_delta_prefix_short/read_utf8` | 14.528 ms ± 0.1% 4.30 GiB/s | — | — | |
| `byte_array_delta_prefix_nullable_half/read` | 16.704 ms ± 0.0% 3.74 GiB/s | 264.373 ms | 15.83x | 907.24 µs |
| `byte_array_delta_prefix_nullable_half/read_wide` | 16.685 ms ± 0.1% 3.75 GiB/s | 252.409 ms | 15.13x | |
| `flba16_delta_prefix/read` | 10.477 ms ± 0.0% 5.97 GiB/s | 197.542 ms | 18.85x | 904.36 µs |
| `flba16_delta_prefix/read_wide` | 10.453 ms ± 0.1% 5.98 GiB/s | 199.292 ms | 19.07x | |

- **`DELTA_LENGTH_BYTE_ARRAY` beats PLAIN on short strings by nearly 2x** (5.352 ms / 11.68 GiB/s vs. 9.746 ms / 6.41 GiB/s on `byte_array_short`), and reaches 52.24 GiB/s on long strings (1.3x the `memcpy` floor).
- **`DELTA_BYTE_ARRAY` reaches 4.69x to 19.07x `arrow-rs`** across all four workloads, despite serial per-value prefix dependency: `arrow-rs` allocates a `Bytes` per reconstructed value where Parkay reconstructs straight into `output.values` (or registers for `FLBA16`).
- **Existing entries against `step3c-base` (`671c50690f`) — zero regressions.** Paired 6-round runs (`step3c-reg-strings`, scan drift up to 0.2%; `step3c-reg-scalars`, scan drift 0.0%), copied from `cargo xtask report step3c-reg-strings.a step3c-reg-strings.b` and `cargo xtask report step3c-reg-scalars.a step3c-reg-scalars.b`:

| Benchmark (`read`) | `step3c-base` | After Step 3c | Change | Verdict |
|---|---|---|---|---|
| `byte_array_nullable_half` | 13.773 ms | 13.814 ms | +0.3% | `~` |
| `byte_array_short` | 9.708 ms | 9.746 ms | +0.0% | `~` |
| `decimal_byte_array` | 6.239 ms | 6.159 ms | -1.0% | faster |
| `flba16` | 951.49 µs | 945.61 µs | -0.1% | `~` |
| `bool` | 684.76 µs | 672.50 µs | -1.8% | faster |
| `int32` | 1.002 ms | 1.002 ms | +0.0% | `~` |
| `int32_delta_sorted` | 6.823 ms | 6.842 ms | +0.4% | `~` |
| `int32_small_pages` | 2.173 ms | 2.117 ms | -2.4% | faster |

- **Cost:** `DELTA_LENGTH_BYTE_ARRAY` kernel (586 lines with tests) + cursor (259 lines); `DELTA_BYTE_ARRAY` kernel (1,470 lines with tests) + cursor (524 lines); hand-built unit tests (890 lines) and integration tests (1,272 lines). In existing source files, 482 lines added and 48 removed: `kernel/delta_binary_packed.rs` +144 (`end_offset` and `decode_i32_values`), `column/page.rs` +90, `column/framing.rs` +59, `column/prepare.rs` +44, `kernel/convert.rs` +39, `kernel/errors.rs` +29, and smaller edits. Benchmark fixtures in `bench-support`: +208 lines. These are the increment's first form; the review pass below replaced most of it.

### Review pass: one decoder per encoding, each fast path measured alone (2026-12-02)

A review of the increment found its decode correct (a differential harness of 52 million rows against arrow-rs, and 60,000 corrupted files, without a mismatch or a panic) and its structure heavy. The pass rebuilt it:

- **Kernel decoders.** `DeltaLengthByteArrayDecoder` and `DeltaByteArrayDecoder` are `Copy` cursors over a values section, as `DeltaDecoder` is over a stream, holding their streams' positions; the free functions, the two input and three result types, and the two-call skip protocol (`DeltaByteArraySkipBlock`) are gone. Every byte-array decoder takes one `ByteArrayOutput` and returns `ByteArrayDecoded`. `DELTA_BYTE_ARRAY`'s value before the next is handed to every call the same way, the reader's `Vec<u8>`; its kernel is a module of four files (the decoder, byte arrays, fixed-width values, decimals).
- **One copy of the delta decode.** `decode_i32_values`, a line-for-line copy of `decode` writing `i32`s, is gone; `end_offset` shares the block-header read with the decode and checks its products for 32-bit targets.
- **Errors.** One `DeltaByteArrayError` (thiserror, in `kernel/errors.rs`) for both encodings' values, surfaced as `ReadError::DeltaByteArray`; `DeltaError` holds only `DELTA_BINARY_PACKED`'s again. A decimal too wide carries its output's size, so no mapping guesses it.
- **Page state.** `DELTA_LENGTH_BYTE_ARRAY`'s cursor is back in the page's values state (`ActivePage` 176 to 184 bytes); `DELTA_BYTE_ARRAY`'s decoder and value stay the reader's, and reach a step with the dictionary in one `ValuesBuffers` (since nested in `ReaderBuffers`, beside the codecs and scratch), which removed both `too_many_arguments` exceptions. The chunk carries one fact for the delta encodings its type allows (`Chunk::delta_encodings`), not two that could disagree.
- **`OutputFull` for `DELTA_BYTE_ARRAY`** asks for every value byte left in the page, prefixes included (it gave the suffix bytes left, 330 bytes where 29.9 KB were needed in the review's case).
- **Measurement.** A nullable 16-byte entry, `flba16_delta_prefix_nullable_half`, and a workload of skips inside pages, `read_sparse` (64 of every 1,024 rows read, the rest skipped), on `SPARSE_ENTRIES`. The tree with them and the increment's code is the snapshot `cleanup-harness`.

**Each fast path against its plain form.** Run `cleanup-v1` (6 paired rounds against `cleanup-harness`, scan drift up to 0.8%) replaced each with the plain code the review proposed; each moves only its own entries. Copied from `cargo xtask report cleanup-v1.a cleanup-v1.b`:

| Plain form in place of | Benchmark | `cleanup-harness` | Plain form | Change | Verdict |
|---|---|---|---|---|---|
| 8-lane tree prefix sum (a one-add-a-value loop) | `byte_array_delta_length_short/read` | 5.345 ms | 6.084 ms | +15.1% | slower |
| | `byte_array_delta_length_utf8/read` | 4.115 ms | 4.601 ms | +12.1% | slower |
| | `byte_array_delta_length_nullable_half/read` | 9.631 ms | 10.485 ms | +8.5% | slower |
| Back-to-front skip (every value rebuilt front to back) | `byte_array_delta_prefix_short/read_sparse` | 9.456 ms | 41.494 ms | +336.8% | slower |
| | `byte_array_delta_prefix_long/read_sparse` | 1.137 ms | 4.282 ms | +277.4% | slower |
| | `flba16_delta_prefix/read_sparse` | 10.171 ms | 19.586 ms | +92.7% | slower |
| 16-byte `u128` blend (the copying loop) | `flba16_delta_prefix/read` | 10.461 ms | 12.220 ms | +17.1% | slower |
| 16-byte nullable rows by blocks and table (in place, a copy per run; and no blend) | `flba16_delta_prefix_nullable_half/read` | 8.806 ms | 13.780 ms | +56.5% | slower |

The rest of the structure moved nothing measurable: `byte_array_short`, `byte_array_nullable_half`, `byte_array_dict_short`, `decimal_byte_array`, `int32`, `int32_small_pages` (the larger `ActivePage`), and `int32_delta_sorted` were all `~`, and the `DELTA_BYTE_ARRAY` reads were `~` or faster (`byte_array_delta_prefix_nullable_half/read` -1.7%).

**All four kept.** Run `cleanup-v2`, the four restored, against `cleanup-harness` (copied from `cargo xtask report cleanup-v2.a cleanup-v2.b`), was `~` or faster on every entry but the fixed-width skips: `flba16_delta_prefix_nullable_half/read_sparse` +8.0% slower, confirmed at +9.8% (and `flba16_delta_prefix/read_sparse` +10.5%) in `cleanup-v2-sparse`. A profile diff against the increment's code (`sparse-flba-old`) located nothing past a point; what had changed was that the skip checked fixed-width lengths a value at a time and stored each suffix's start. Checking a fixed-width block's lengths at once, as a read does, and finding each suffix from the block's end while walking back, run `cleanup-v3-sparse` against `cleanup-harness`:

| Benchmark (`read_sparse`) | `cleanup-harness` | After | Change | Verdict |
|---|---|---|---|---|
| `byte_array_delta_prefix_long` | 1.118 ms | 1.028 ms | -7.9% | faster |
| `byte_array_delta_prefix_short` | 9.449 ms | 8.262 ms | -12.4% | faster |
| `flba16_delta_prefix` | 10.151 ms | 7.268 ms | -28.5% | faster |
| `flba16_delta_prefix_nullable_half` | 6.826 ms | 5.626 ms | -17.8% | faster |

And the reads, from `cleanup-v2` (the skip change does not reach them):

| Benchmark | `cleanup-harness` | After | Change | Verdict |
|---|---|---|---|---|
| `byte_array_delta_length_short/read` | 5.308 ms | 5.317 ms | +0.1% | `~` |
| `byte_array_delta_length_long/read` | 1.199 ms | 1.203 ms | -0.0% | `~` |
| `byte_array_delta_length_utf8/read_utf8` | 11.457 ms | 11.389 ms | -0.6% | `~` |
| `byte_array_delta_prefix_short/read` | 14.054 ms | 13.647 ms | -2.6% | faster |
| `byte_array_delta_prefix_long/read` | 6.114 ms | 5.978 ms | -2.0% | `~` |
| `flba16_delta_prefix/read` | 10.661 ms | 10.320 ms | -2.5% | faster |
| `flba16_delta_prefix_nullable_half/read` | 8.852 ms | 8.810 ms | -0.8% | `~` |

`flba16_delta_prefix_nullable_half/read` is 12.55x arrow-rs (110.546 ms) at 8.810 ms, beside a 891.33 µs `memcpy` floor.

- **Cost:** the kernels are 343 lines (`DELTA_LENGTH_BYTE_ARRAY`) and 1,003 in four files (`DELTA_BYTE_ARRAY`: 422, 237, 227, 117), their tests 197 and 404; the column cursors 102 and 240 lines. `src/` went from 30,293 lines to 30,082 and `tests/` from 8,048 to 7,222 over the pass: the byte-array and decimal integration tests run over every encoding instead of each delta file copying them.

## `ALP` (2026-12-02)

Step 3d adds `ALP` (`ALP = 10`, Adaptive Lossless floating-Point) decoding for `FLOAT` and `DOUBLE`. `arrow-rs` 60.2.0 implements both ALP encoding and decoding, so benchmarks compare Parkay against `arrow-rs` 60.2.0, `memcpy` of the output, and the decoder's own unpack + reverse-FOR + two-multiply bound.

### Cost sketch (written before the code)

| Workload / Stage | Floor | Expected |
|---|---|---|
| Required `FLOAT` / `DOUBLE`, no exceptions | `memcpy` + bit-unpack + FOR add + 2× FP multiply | Each vector holds `vector_size` (default 1,024) bit-packed unsigned deltas (`bit_width` in `0..=32` or `0..=64`), a frame-of-reference integer, and `(exponent, factor)`. With `bit_width` around 10–14 bits on 2-decimal data, the input is 3–6x smaller than the output; work is CPU-bound on bit-unpacking, integer-to-float conversion (`scvtf`), and the two normative IEEE-754 multiplications (`* 10^f * 10^-e`). Fusing 8-value group unpacking with FOR add + scale in registers (avoiding a full-vector or stack-tile intermediate pass) and eliding `* 1.0` when `factor == 0` are candidate fast paths to measure against the plain staged decoder. |
| Required `FLOAT` / `DOUBLE`, ~10% exceptions | Decode + positional raw-bit overwrites | Exceptions are stored as `u16` positions + raw IEEE-754 bytes (4 or 8 bytes, no NaN canonicalization). Vector validation checks all positions `< vector_len` once on vector entry; patching overwrites `output[pos]` with the stored bytes. Expect modest overhead proportional to exception rate. |
| Constant (`bit_width == 0`) vectors | `memcpy` / store bandwidth | All deltas are 0; precompute the single decoded value once and fill the output slice without unpacking, matching the `memcpy` floor. |
| Nullable `FLOAT` / `DOUBLE` (50% nulls) | Decode of dense values + `spread_values::<4\|8>` + RLE levels | Decodes dense non-null values into a 16 KiB stack block (`dense_blocks.rs`) and spreads via the 8-row table, as `DELTA_BINARY_PACKED` does. |
| `read_sparse` (64 rows of every 1,024) | Decode of 1/16 of values + O(1) vector-offset jumps | ALP's per-page vector offset table lets `skip` jump whole vectors in O(1) without touching skipped bytes, and skip within a vector by bit-index arithmetic without unpacking. Tracking sorted exception positions avoids O(exceptions) rescans on small sub-vector reads. |

Fixtures: `float_alp`, `float_alp_exceptions`, `float_alp_nullable_half`, `double_alp`, `double_alp_exceptions`, and `double_alp_nullable_half` (all uncompressed, 64 MiB of output, written with `arrow-rs` `Encoding::ALP`), with `read_sparse` over both clean and exception-bearing `FLOAT` and `DOUBLE` entries.

### What was built

- **Kernel decoder (`AlpDecoder`, `src/kernel/alp.rs`)**: `Copy`, borrow-free cursor (`size_of::<AlpDecoder>() <= 56` bytes, `ActivePage <= 184` bytes), allocating nothing. Validates the 7-byte ALP header (`compression_mode == 0`, `integer_encoding == 0`, `log_vector_size in 3..=15`, `num_elements >= 0`) and offset table bounds in `new`, and parses/validates each vector lazily on demand (`exponent <= 10|18`, `factor <= exponent`, `num_exceptions <= vector_len`, `bit_width <= 32|64`, exact vector byte length, and all exception positions `< vector_len`). All 13 error variants live in `AlpError` (`src/kernel/errors.rs`, `<= 12` bytes), surfaced as `ReadError::Alp`.
- **Decoding & scaling**: `bit_width == 0` fills with the single precomputed value; partial leading/trailing 8-value groups unpack through a zero-padded stack copy so borrowed slices need no padding; aligned full 8-value groups unpack in 128-element L1-resident stack tiles via `unpack_groups_u32`/`unpack_groups_u64` and run a NEON-vectorized reverse-FOR + `scvtf` + IEEE-754 decimal scaling pass (`factor == 0` elides the identity `* 1.0` multiply; `factor > 0` runs the exact two-step `((n as f32|f64) * 10^f) * 10^-e`). Exceptions overwrite raw IEEE-754 bytes directly (preserving custom NaN payloads, `-0.0`, `±Inf`, and subnormals bit-for-bit).
- **O(1) skipping**: intra-vector skips advance the cursor without unpacking; cross-vector skips jump directly via the `u32` offset table while preserving contiguity validation when landing on the immediately next unparsed vector.
- **Column cursor & framing (`src/column/alp.rs`, `framing.rs`, `chunk.rs`)**: `AlpCursor` mirrors `DeltaCursor` and uses `decode_dense_blocks::<4|8>` for nullable pages. `Chunk::type_encodings` unifies the three pairwise-disjoint type-specific encoding families (`DeltaBinaryPacked`, `Alp`, `DeltaByteArray`, `None`), rejecting `ALP` on any non-`FLOAT`/`DOUBLE` column as `PageError::EncodingNotAllowed`. All-null pages accept both 0-byte sections and 7-byte zero-element headers (what `arrow-rs` writes), rejecting trailing bytes via `check_page_end`.

### Profiles and fast-path tuning (2026-12-02)

Note: background host load (`sqlemma-run` / `integration`) was active during measurements, so benchmarks were run with `--allow-noisy` and all fast-path decisions were made from 6-round paired alternating runs (`--against`) with per-group `scan` drift controls.

**Baseline profile (`step3d-plain`, `cargo xtask profile --breakdown`):**
- `column_float_alp/read`: `48.3%` in `AlpDecoder::decode` (16-wide NEON `add.4s` + `scvtf.4s` + two `fmul.4s` over the 128-element stack tile), `48.3%` in `unpack_groups_u32`, `3.4%` in framing/page/reader.
- `column_float_alp_exceptions/read`: `55.9%` in `AlpDecoder::decode`, `41.0%` in `unpack_groups_u32`.
- `column_float_alp_exceptions/read_sparse`: `64.1%` in `AlpDecoder::decode`, `12.8%` in `column::reader`, `12.1%` in `column::page`, `7.6%` in `unpack_groups_u32`.

Three candidate fast paths were measured individually in paired 6-round runs:

| Candidate | Compared against | Benchmark | Before | After | Change | Verdict |
|---|---|---|---|---|---|---|
| **1. `factor == 0` single-multiply** (`step3d-cand1`, **kept**) | `step3d-plain` | `double_alp/read` | 2.176 ms | 1.943 ms | -11.6% | faster |
| | | `float_alp/read` | 3.066 ms | 2.827 ms | -7.9% | faster |
| | | `double_alp_nullable_half/read` | 3.349 ms | 3.298 ms | -1.6% | `~` |
| | | `float_alp_nullable_half/read` | 5.748 ms | 5.711 ms | -0.5% | `~` |
| **2. Fused 8-group unpack + FOR + scale** (`step3d-cand2-req`, **rejected**) | `step3d-cand1` | `double_alp/read` | 1.879 ms | 1.944 ms | +3.5% | slower |
| | | `double_alp_exceptions/read` | 2.224 ms | 2.266 ms | +1.8% | slower |
| | | `float_alp/read` | 2.788 ms | 3.253 ms | +16.7% | slower |
| **3a. Uninlined validation + indexed sorted cursor** (`step3d-cand3`, **refined**) | `step3d-cand1` | `double_alp_exceptions/read` | 2.222 ms | 2.290 ms | +2.6% | `~` |
| | | `double_alp_exceptions/read_sparse` | 761.05 µs | 711.86 µs | -6.3% | faster |
| | | `float_alp_exceptions/read` | 3.393 ms | 3.490 ms | +3.0% | slower |
| | | `float_alp_exceptions/read_sparse` | 1.393 ms | 1.279 ms | -8.1% | faster |
| **3b. Inlined NEON `cmhi.8h` validation + zipped full-vector/sorted-cursor patch** (`step3d-cand3b`, **kept**) | `step3d-cand1` | `double_alp_exceptions/read` | 2.247 ms | 2.240 ms | -0.4% | `~` |
| | | `double_alp_exceptions/read_sparse` | 778.55 µs | 677.56 µs | -12.2% | `~` |
| | | `float_alp_exceptions/read` | 3.400 ms | 3.394 ms | -0.2% | `~` |
| | | `float_alp_exceptions/read_sparse` | 1.493 ms | 1.229 ms | -16.0% | faster |

- **Kept: Candidate 1 (`factor == 0` single-multiply, ~16 lines).** When `factor == 0`, `POW10[0] == 1.0`, and every integer converted via `i32 as f32` / `i64 as f64` is finite and non-`-0.0`, so eliding `* 1.0` is bit-identical and removes 1/3 of the FP ops in the NEON loop (-11.6% `DOUBLE`, -7.9% `FLOAT`).
- **Rejected: Candidate 2 (fused 8-group unpack + FOR + scale, reverted).** Unlike x86-64 AVX2 hand-written intrinsics in `arrow-go`, fusing scalar/NEON bit-unpacking directly with `scvtf` + `fmul` on Apple Silicon AArch64 introduced cross-bank GPR↔NEON transfers, `zip1`/`zip2` transpose shuffles, register pressure, and ~60 KiB of monomorphized code across 96 widths, slowing `float_alp/read` by +16.7% and `double_alp/read` by +3.5%. The 128-element L1-resident tile lets `unpack_groups_*` and the 16-wide pure-NEON scale loop pipeline cleanly without contention.
- **Kept: Candidate 3b (inlined branchless `cmhi.8h` position validation + zipped full-vector scatter & sorted-cursor partial patch, ~50 lines).** Replacing the indexed `while` loop with zipped slices and a dedicated full-vector path eliminated Candidate 3a's +3.0% regression on dense reads while cutting `read_sparse` on exception-bearing vectors by -12.2% to -16.0%.

### Against `arrow-rs` and the floor

Run `step3d-final` (unpaired, full, tree `33a77539e4`, `--allow-noisy`), copied from `target/xtask/runs/step3d-final.txt`, beside the `arrow-rs` 60.2.0 reference and `memcpy` floor saved on 2026-12-02:

| Benchmark | `step3d-final` | `arrow-rs` 60.2.0 | Speedup | `memcpy` floor |
|---|---|---|---|---|
| `double_alp/read` | 1.884 ms ± 0.3% 33.17 GiB/s | 3.228 ms | 1.71x | 1.020 ms |
| `double_alp/read_wide` | 2.089 ms ± 0.1% 29.92 GiB/s | 2.868 ms | 1.37x | |
| `double_alp/read_sparse` | 594.00 µs ± 0.3% 105.22 GiB/s | — | — | |
| `double_alp_exceptions/read` | 2.200 ms ± 0.2% 28.41 GiB/s | 4.269 ms | 1.94x | 993.35 µs |
| `double_alp_exceptions/read_wide` | 2.353 ms ± 0.1% 26.56 GiB/s | 3.223 ms | 1.37x | |
| `double_alp_exceptions/read_sparse` | 678.15 µs ± 0.3% 92.16 GiB/s | — | — | |
| `double_alp_nullable_half/read` | 3.227 ms ± 0.1% 19.37 GiB/s | 4.040 ms | 1.25x | 994.09 µs |
| `double_alp_nullable_half/read_wide` | 3.106 ms ± 0.1% 20.12 GiB/s | 3.372 ms | 1.09x | |
| `float_alp/read` | 2.789 ms ± 0.1% 22.41 GiB/s | 5.113 ms | 1.83x | 1.020 ms |
| `float_alp/read_wide` | 2.877 ms ± 1.1% 21.72 GiB/s | 4.688 ms | 1.63x | |
| `float_alp/read_sparse` | 1.115 ms ± 3.9% 56.05 GiB/s | — | — | |
| `float_alp_exceptions/read` | 3.584 ms ± 0.6% 17.44 GiB/s* | 5.385 ms | 1.50x | 1.005 ms |
| `float_alp_exceptions/read_wide` | 3.597 ms ± 0.6% 17.38 GiB/s* | 5.301 ms | 1.47x | |
| `float_alp_exceptions/read_sparse` | 1.538 ms ± 3.4% 40.64 GiB/s* | — | — | |
| `float_alp_nullable_half/read` | 5.849 ms ± 2.0% 10.68 GiB/s | 6.390 ms | 1.09x | 997.58 µs |
| `float_alp_nullable_half/read_wide` | 5.535 ms ± 0.8% 11.29 GiB/s | 6.062 ms | 1.10x | |

*\*In the cleaner paired run `step3d-cand3b`, `float_alp_exceptions/read` measured `3.394 ms` (`18.41 GiB/s`, `1.59x` arrow-rs) and `float_alp_exceptions/read_sparse` measured `1.229 ms` (`50.87 GiB/s`); an external `integration` process spiked CPU during the `float_alp*` tail of the unpaired `step3d-final` run (`scan` drifted +3.5%).*

- **1.09x to 1.94x `arrow-rs` 60.2.0** across every entry, reaching **33.17 GiB/s** on `DOUBLE` (1.85x the `memcpy` floor) and **22.41 GiB/s** on `FLOAT` (2.73x `memcpy`), while nullable entries also pack Arrow validity bitmaps and spread into Arrow slots (work `arrow-rs`'s `read_records` skips).

## Optional structs (Step 4a, 2026-12-02)

Step 4a adds multi-bit definition-level decoding (`definition_level_max` in `2..=255`, `repetition_level_max == 0`) and single-pass per-leaf ancestor validity bitmaps via `ColumnOutput::with_ancestors(&mut [AncestorValidity])`.

### Cost sketch and fixtures

| Workload / Stage | Floor | Expected |
|---|---|---|
| Optional struct `INT32` (`def_max` 2 or 3), mixed bit-packed levels (~50% leaf valid, 25% struct null, 25% leaf null) | `memcpy` (64 MiB values) + 2-bit level decode + `spread_values::<4>` | Each row carries a 2-bit definition level (2× the level input of flat nullable `def_max == 1`). Unpacking 2-bit levels to `u8` bytes and comparing per threshold in scalar loops costs ~2–3× more than `BitRleDecoder`; direct 2-bit bit-plane compaction (`bit0`, `bit1`) turns every threshold `1..=3` into one bitwise op per 64 rows, approaching flat nullable `def_max == 1` speed. |
| Optional struct `INT32` (`def_max` 2 or 3), mostly-valid (~95% leaf valid, ~3% leaf null, ~2% struct null; short RLE runs + occasional bit-packed groups) | `memcpy` + RLE run headers + `spread_values::<4>` | Mostly-valid runs are dominated by RLE run-header decoding (`read_rle_varint`) and spreading dense values over mostly-1 validity words. Adding 1–2 ancestor bitmaps adds one `fill_bits` / `BitCursor` word write per run/block. |
| Flat columns (`def_max` 0 and 1) | Unchanged (`step4a-base`) | `BitRleDecoder` (`PageLevels::BitMixed`) and required fast paths remain untouched; `ColumnOutput` carries `&mut []` ancestors with zero work when empty. |

Fixtures (`bench-support/src/columns.rs`, `benches/column.rs`, 64 MiB output = 16,777,216 `INT32` rows each, uncompressed):
- `int32_struct_d2_mixed` (`def_max == 2`, 50% valid / 25% level-1 / 25% level-0; `read`, `read_1anc`, `read_wide`)
- `int32_struct_d2_mostly_valid` (`def_max == 2`, ~95% valid / ~3% level-1 / ~2% level-0; `read`, `read_1anc`, `read_wide`)
- `int32_struct_d3_mixed` (`def_max == 3`, 50% valid / ~17% each of levels 0, 1, 2; `read`, `read_1anc`, `read_2anc`, `read_wide`)
- `int32_struct_d3_mostly_valid` (`def_max == 3`, ~95% valid / ~5% across levels 0..=2; `read`, `read_1anc`, `read_2anc`, `read_wide`)

### Flat-column regression check vs. `step4a-base`

Before optimizing multi-bit levels, flat benchmarks were checked against `step4a-base` (`5fa9f00b7c`, tree `d7650e949b`, 6 paired rounds each, scan drift up to 0.2%). Copied from `cargo xtask report step4a_reg_a.a step4a_reg_a.b` and `step4a_reg_b.a step4a_reg_b.b`:

| Benchmark (`read`) | `step4a-base` | Step 4a (pre-opt) | Change | Verdict |
|---|---|---|---|---|
| `column_int32/read` | 989.85 µs ± 0.2% 63.14 GiB/s | 995.28 µs ± 0.2% 62.80 GiB/s | +0.6% | slower |
| `column_int32_nullable_none/read` | 1.049 ms ± 0.1% 59.59 GiB/s | 1.057 ms ± 0.3% 59.14 GiB/s | +0.7% | slower |
| `column_int32_nullable_half/read` | 3.436 ms ± 0.3% 18.19 GiB/s | 3.444 ms ± 0.7% 18.15 GiB/s | +0.0% | `~` |
| `column_int32_nullable_dense/read` | 6.825 ms ± 0.2% 9.16 GiB/s | 6.825 ms ± 0.3% 9.16 GiB/s | -0.0% | `~` |
| `column_int32_dict_nullable_half/read` | 7.062 ms ± 0.1% 8.85 GiB/s | 7.074 ms ± 0.0% 8.83 GiB/s | +0.2% | slower |
| `column_byte_array_nullable_half/read` | 13.676 ms ± 0.2% 4.57 GiB/s | 13.761 ms ± 0.1% 4.54 GiB/s | +0.5% | slower |

Every flat benchmark stayed within +0.7% of `step4a-base` (and the optimization pass below later sped up `column_int32_nullable_dense/read` by -6.3% and moved `column_int32_nullable_half/read` -1.1%).

### Profile and optimization pass (vs. `step4a-preopt`)

The initial Step 4a implementation (`step4a-preopt`, commit `ebf935a014`, tree `c69e7d9733`) unpacked multi-bit levels through `unpack_groups_u8` into `[u8; 64]`, built masks with scalar per-byte loops (`levels_ge_mask_64`), and reopened `BitWriter` per 64-row block for each ancestor. It ran at 0.44–0.47x `arrow-rs` on mixed struct workloads (`9.008 ms` vs `4.152 ms` on `int32_struct_d2_mixed/read`, `13.015 ms` with 1 ancestor, `16.170 ms` with 2 ancestors).

**Profiles (`cargo xtask profile --breakdown`):**
- `step4a_d2_1anc` (`int32_struct_d2_mixed/read_1anc`, pre-opt, 6,528 samples):
  - `40.49%` `parkay::primitives::bitmap` (scalar `levels_ge_mask_64` + per-block `write_word_bits`)
  - `20.44%` `parkay::column::page` (`decode_multi_levels`)
  - `20.07%` `parkay::primitives::spread`
  - `16.74%` `parkay::primitives::bitpack` (`unpack_groups_u8` for 2-bit levels)
  - `1.24%` `parkay::encoding::rle`
- `step4a_d2_mostly` (`int32_struct_d2_mostly_valid/read`, pre-opt, 6,800 samples):
  - `35.13%` `parkay::primitives::spread`
  - `23.22%` `parkay::encoding::rle` (varint header + repeated-value reads)
  - `17.87%` `parkay::column::page`
  - `9.49%` `parkay::primitives::bitmap`
  - `8.03%` `libc memory`
  - `4.99%` `parkay::primitives::bitpack`

Four targeted optimizations were applied (tree `76fd47d758`, zero `unsafe`):
1. **Direct 2-bit bit-plane decoding (`walk_bit_packed_2bit` / `compact_even_bits` / `LevelRun::BitPlanes2`, `src/encoding/rle.rs`)**: for `bit_width == 2` (`max_level` 2 or 3), decodes raw `u64` words straight into compacted 32-bit even/odd bit-planes without unpacking to `[u8; 64]`. With 0 ancestors (`!EMIT_RUNS`), only the leaf plane is compacted; with ancestors (`EMIT_RUNS`), `(bit0, bit1)` is emitted once so thresholds `1`, `2`, and `3` reduce to `bit0 | bit1`, `bit1`, and `bit0 & bit1` per 64 rows.
2. **Exact 8-lane SWAR `levels_ge_mask_64` (`src/primitives/bitmap.rs`)**: replaces scalar byte-by-byte comparison for `bit_width` `3..=8` with exact 8-byte SWAR comparison (valid for all `0..=255`, exhaustively unit-tested over all 65,536 pairs).
3. **Borrow-free 24-byte `BitCursor` (`src/primitives/bitmap.rs`, `src/column/page.rs`)**: factored out of `BitWriter` so `decode_multi_levels` streams up to 8 ancestor bitmaps on the stack across an entire batch without reopening `BitWriter` per 64-row block.
4. **Inline 1- and 2-byte `read_rle_varint` + 1-byte `read_run_header_byte` (`src/encoding/rle.rs`)**: fast inline header decode shared by both `LevelRleDecoder` and `BitRleDecoder` (with a `#[cold]` multi-byte fallback).

**Post-optimization profile (`step4a_d2_1anc_opt`, `int32_struct_d2_mixed/read_1anc`, 7,117 samples):**
- `51.51%` `parkay::primitives::spread` (was `20.07%`; now the dominant stage, matching flat nullable columns)
- `42.49%` `parkay::column::page` (inlined 2-bit bit-plane + `BitCursor` loop)
- `2.37%` `libc memory`
- `1.80%` `parkay::encoding::rle`
- `0.20%` `parkay::primitives::bitpack` (was `16.74%`)
- `0.00%` `parkay::primitives::bitmap` (was `40.49%`)

### Measured results vs. `step4a-preopt`, `arrow-rs` 60.2.0, and the copy floor

Paired 6-round alternating runs (`step4a_opt_d2`, `step4a_opt_d3a`, `step4a_opt_d3b`; tree `76fd47d758` vs. `step4a-preopt` tree `c69e7d9733`; per-group `scan` drift ≤ 1.2%, `≤ 0.3%`, `≤ 0.2%`), beside `arrow-rs` 60.2.0 and `memcpy` floors saved on 2026-12-02 (`reference-column.log`). Copied verbatim from `cargo xtask report step4a_opt_d2.a step4a_opt_d2.b`, `step4a_opt_d3a`, and `step4a_opt_d3b`:

| Benchmark | `step4a-preopt` | Step 4a (final) | Change | `arrow-rs` 60.2.0 | Speedup | `memcpy` floor |
|---|---|---|---|---|---|---|
| `int32_struct_d2_mixed/read` | 9.035 ms ± 1.2% 6.92 GiB/s | 4.008 ms ± 1.0% 15.60 GiB/s | -55.8% faster | 4.152 ms | 1.04x | 899.36 µs |
| `int32_struct_d2_mixed/read_1anc` | 13.070 ms ± 1.3% 4.78 GiB/s | 5.357 ms ± 1.3% 11.67 GiB/s | -58.9% faster | — | — | |
| `int32_struct_d2_mixed/read_wide` | 8.867 ms ± 1.4% 7.05 GiB/s | 3.808 ms ± 1.1% 16.41 GiB/s | -57.0% faster | 3.877 ms | 1.02x | |
| `int32_struct_d2_mostly_valid/read` | 7.818 ms ± 1.2% 7.99 GiB/s | 5.741 ms ± 1.0% 10.89 GiB/s | -26.5% faster | 7.434 ms | 1.29x | 895.22 µs |
| `int32_struct_d2_mostly_valid/read_1anc` | 10.347 ms ± 2.6% 6.04 GiB/s | 7.111 ms ± 0.9% 8.79 GiB/s | -31.5% faster | — | — | |
| `int32_struct_d2_mostly_valid/read_wide` | 7.685 ms ± 2.4% 8.13 GiB/s | 5.651 ms ± 1.1% 11.06 GiB/s | -26.8% faster | 7.040 ms | 1.25x | |
| `int32_struct_d3_mixed/read` | 8.924 ms ± 1.2% 7.00 GiB/s | 3.987 ms ± 1.4% 15.67 GiB/s | -55.2% faster | 4.185 ms | 1.05x | 902.80 µs |
| `int32_struct_d3_mixed/read_1anc` | 12.830 ms ± 0.9% 4.87 GiB/s | 5.339 ms ± 1.4% 11.71 GiB/s | -58.3% faster | — | — | |
| `int32_struct_d3_mixed/read_2anc` | 16.268 ms ± 1.0% 3.84 GiB/s | 5.783 ms ± 1.6% 10.81 GiB/s | -64.5% faster | — | — | |
| `int32_struct_d3_mixed/read_wide` | 8.713 ms ± 0.9% 7.17 GiB/s | 3.815 ms ± 1.6% 16.38 GiB/s | -56.2% faster | 3.884 ms | 1.02x | |
| `int32_struct_d3_mostly_valid/read` | 7.785 ms ± 2.8% 8.03 GiB/s | 5.775 ms ± 1.3% 10.82 GiB/s | -26.1% faster | 7.465 ms | 1.29x | 904.62 µs |
| `int32_struct_d3_mostly_valid/read_1anc` | 10.223 ms ± 3.9% 6.11 GiB/s | 7.131 ms ± 1.9% 8.77 GiB/s | -30.5% faster | — | — | |
| `int32_struct_d3_mostly_valid/read_2anc` | 12.024 ms ± 2.2% 5.20 GiB/s | 7.801 ms ± 1.6% 8.01 GiB/s | -35.8% faster | — | — | |
| `int32_struct_d3_mostly_valid/read_wide` | 7.680 ms ± 2.8% 8.14 GiB/s | 5.662 ms ± 1.1% 11.04 GiB/s | -26.7% faster | 7.039 ms | 1.24x | |
| `int32_nullable_half/read` (flat control) | 3.502 ms ± 2.4% 17.85 GiB/s | 3.470 ms ± 0.5% 18.01 GiB/s | -1.1% `~` | 4.444 ms | 1.28x | |
| `int32_nullable_dense/read` (flat control) | 6.858 ms ± 1.2% 9.11 GiB/s | 6.444 ms ± 1.3% 9.70 GiB/s | -6.3% faster | 16.297 ms | 2.53x | |
| `int32_nullable_dense/read_wide` (flat control) | 6.865 ms ± 1.4% 9.10 GiB/s | 6.432 ms ± 1.2% 9.72 GiB/s | -6.0% faster | 16.314 ms | 2.54x | |

*Note: on `int32_struct_d2/d3`, Parkay's `read` packs Arrow validity bitmaps and spreads dense values into Arrow row slots (and `read_1anc`/`read_2anc` additionally pack 1–2 ancestor struct validity bitmaps in the same pass); `arrow-rs`'s `read_records` benchmark reads dense values plus raw `i16` definition levels without building Arrow validity bitmaps. Even with that extra work, Parkay beats `arrow-rs` on every comparable workload (**1.02x to 1.29x**), and adding a second ancestor bitmap costs only **+0.44 ms** (+8%) on mixed and **+0.67 ms** (+9%) on mostly-valid.*

- **Complexity cost:** net `src/` delta is +2,026 lines (`encoding/rle.rs` +1,250 including unit tests, `column/page.rs` +279, `primitives/bitmap.rs` +162, `column/reader.rs` +112, `primitives/bitpack.rs` +103, `column/output.rs` +80, `errors.rs` +31, `page/body.rs` +4, plus small wiring edits). `LevelRleDecoder` is 12 bytes (`Copy`), `PageLevels` is 16 bytes, and `ActivePage` remains `<= 184` bytes; zero allocations in steady state and zero `unsafe`.

## Stack staging buffer alignment audit & reference baseline refresh (2026-12-04)

Follow-up to Phase 5 of the architecture cleanup (`IndexBuf` in `src/column/layout/dictionary.rs`, where Criterion's `alloca` stack padding periodically placed a 2 KiB stack array across an Apple Silicon 16 KiB OS page boundary at +300–450 µs cost). We refreshed all stale `arrow-rs` column reference baselines and audited every fixed-size stack staging buffer across `src/` for 16 KiB page-boundary cliffs.

### Audit inventory of fixed-size stack staging buffers (`src/`)

All 11 fixed-size stack staging buffers on column decode paths (tested across stack-padding offsets via `PAD` against the pre-audit `9792c5053d` binary):

| Location | Buffer & size | Current alignment | Stack-offset (`PAD`) sweep & `+16384` check | Verdict & action |
|---|---|---|---|---|
| `src/column/layout/dictionary.rs:38` | `IndexBuf` (`[u32; 512]`, 2,048 B) | `#[repr(align(2048))]` | `byte_array_dict_short/read_codes` at `PAD=0, 2048, 16384`: `743.7–753.8 µs` (`1.4%` total spread) | Verified flat control; unchanged |
| `src/encoding/byte_stream_split.rs:64` | `words` -> `WordBlock` (`[[[u8; 4]; 64]; 4]`, 1,024 B) | `#[repr(align(1024))]` (added) | `flba16_split/read` jumped `+17–21%` (`4.519–4.692 ms` off-cliff vs `5.254–5.557 ms` at `PAD=13312/13824` and repeated at `PAD=29696 = 13312 + 16384`) | **Confirmed 16 KiB cliff; fixed with `WordBlock` + `#[inline(never)] fn decode_byte_stream_split_words`** |
| `src/column/layout/blocks.rs:71` | `block` (`[u8; 16384]`, 16,384 B) | 8-byte aligned (`sp + 0x38`) | `float_split_nullable_half/read` varied `4.770–5.552 ms` without `+16384` repeatability; paired A/B with `DenseBlock` (`#[repr(align(16384))]`) mixed `-1.2%..+1.0%` and kept `5.2%` spread (`4.557–4.794 ms`) vs `5.4%` unaligned | **Reverted `DenseBlock`** (net wash, ~64 KiB guard-probed stack frame) |
| `src/column/layout/blocks.rs:133` | `block` (`[u8; 256]`, 256 B) | Unaligned | `bool_rle_nullable_half/read`: `12.705–13.529 ms` at 1 KiB steps (non-periodic `12.731–12.934 ms`); 128 B fine sweep (`0..=16256`, `n=128`): `12.712–13.173 ms` (`+3.2%` max, 0 spikes > +5%) | Clean; unchanged |
| `src/encoding/alp.rs:898` | `tile` (`[T::Int; 128]`, 512 B `f32` / 1,024 B `f64`) | `T::Int` (4 / 8 B) | `double_alp/read`: `1.876–1.985 ms` (0 spikes); `float_alp/read` 256 B fine sweep (`0..=16128`, `n=64`): `2.767–2.816 ms` (`+0.9%` max, 0 spikes > +5%) | Clean; unchanged |
| `src/encoding/delta_binary_packed.rs:335,358` | `deltas` (`[T; 128]`, 512 B `i32` / 1,024 B `i64`) | `T` (4 / 8 B) | `int32_delta/read` `6.685–7.103 ms` (`6.690–6.843 ms` repeats); `int32_delta_sorted/read` 256 B sweep (0 spikes); `int64_delta_sorted/read` 512 B sweep (`2.604–2.664 ms` repeatable) | Clean; unchanged |
| `src/encoding/delta_byte_array/mod.rs:133,244` | `LengthBlocks` (`[i32; 512] x 2`, 4,096 B) | 4-byte aligned | 2 KiB sweeps on `flba16_delta_prefix/read` (`10.131–10.528 ms`, `3.8%` spread) and `byte_array_delta_prefix_short/read` (`13.403–13.936 ms`, `3.9%` spread) | Clean; unchanged |
| `src/encoding/delta_length_byte_array.rs:133`, `src/column/layout/convert.rs:214` | `lengths` (`[i32; 512]`, 2,048 B) | 4-byte aligned | `decimal_byte_array_delta_length/read`: `7.241–7.333 ms` (`1.3%` spread); `byte_array_delta_length_short/read_sparse`: `3.874–4.431 ms` across `+16384` (no periodicity) | Clean; unchanged |
| `src/column/layout/dictionary.rs:220` | `FixedGather::<W>::DenseScratch` (`2/4/8 KiB`) | Aligned by `IndexBuf` | `int32_dict_nullable_half/read`: `7.028–7.313 ms` (`4.0%` spread); `decode_dict_fixed_rows` already 2 KiB-aligns `sp` via `IndexBuf` | Clean; unchanged |
| `src/column/layout/convert.rs:166` | `convert_split_decimals` (`[u8; 4096]`, 4,096 B) | Unaligned | Cold/unbenchmarked fixed decimal split path | Left untouched |
| `src/encoding/rle/byte.rs:209`, `bit_packed_msb.rs:101` | `symbols` (`[u8; 64]`, 64 B) | Unaligned | Unused on `d2`/`d3` structs (which decode via 2-bit bit-planes) | Left untouched |

### `WordBlock` in `src/encoding/byte_stream_split.rs` (`flba16_split/read` 16 KiB cliff fix)

- **Root cause:** On `W == 16`, `decode_byte_stream_split` Stages 1 and 2 write `[[[u8; 4]; 64]; 4]` (`1,024 B`) via `st4.16b` byte-interleave stores and immediately reload those 4 streams 256 B apart for Stage 2 32-bit word interleaving. With unaligned `sp` (`sub sp, sp, #0x450`), crossing a 16 KiB OS page boundary inside `words` caused repeatable **+17–21% (+750–800 µs)** store-forwarding stalls (the `bss-final` baseline in Step 3b above, at `5.331 ms`, was sitting on this cliff).
- **Fix:** Wrapped `words` in `#[repr(align(1024))] struct WordBlock([[[u8; 4]; WORD_BLOCK_VALUE_COUNT]; WORD_COUNT_MAX]);` (`const _: () = assert!(size_of::<WordBlock>() == 1024);`) and factored the `W > 8` body into an out-of-line `#[inline(never)] fn decode_byte_stream_split_words`.
- **Disassembly check (`nm` + `objdump`):** `decode_byte_stream_split_words::<16>` realigns `sp` once (`and sp, x9, #0xfffffffffffffc00`) and preserves all 5 NEON `st4` vector stores; `decode_byte_stream_split::<2/4/8/16>`, `SplitCursor::decode_step`, and `ActivePage::read` retain zero stack realignment.

**Targeted & 1 KiB `PAD` repeatability on `column_flba16_split/read` (before vs. after `WordBlock`):**

| `PAD` (mod 16 KiB) | Before (`9792c5053d`, unaligned) | After `WordBlock` | Change |
|---|---|---|---|
| `3072` (`3072`) | `4544.4 µs`, `4506.0 µs` | `4487.0 µs`, `4526.0 µs` | Flat (off-cliff control) |
| `19456` (`3072`) | `4602.9 µs`, `4616.0 µs` | `4514.2 µs`, `4551.5 µs` | Flat (`+16384` control) |
| `12800` (`12800`) | `4645.4 µs`, `4725.9 µs` | `4507.8 µs`, `4552.4 µs` | Cliff edge smoothed |
| `13312` (`13312`) | `5259.9 µs`, `5334.4 µs` | `4509.3 µs`, `4512.1 µs` | **-14.3% to -15.4%** (cliff gone) |
| `29696` (`13312`) | `5254.1 µs`, `5303.0 µs` | `4512.3 µs`, `4526.7 µs` | **-14.1% to -14.6%** (`+16384` repeat gone) |
| `13824` (`13824`) | `5363.5 µs`, `5556.5 µs` | `4529.6 µs`, `4534.6 µs` | **-15.5% to -18.4%** (peak cliff gone) |
| 16-pt sweep (`0..15360`, 1 KiB step) | `4.519–5.533 ms` (`21.8%` spread) | `4.496–4.596 ms` (`+1.7%` max over `4.517 ms` med) | Page-boundary cliff eliminated |

**Paired 6-round A/B vs. `stack-audit-base` (`3cd1b9e9d9`, tree `aab2d2076c`), copied from `cargo xtask report stack-audit-split.a stack-audit-split.b`** (scan drift `<= 0.1%`; `arrow-rs` and `memcpy` floor from the fresh 2026-12-04 reference save):

| Benchmark | `stack-audit-split.a` | `stack-audit-split.b` | Change | Verdict | `arrow-rs` | Speedup | `memcpy` floor |
|---|---|---|---|---|---|---|---|
| `column_double_split/read` | 2.634 ms ± 0.2% 23.73 GiB/s | 2.631 ms ± 0.2% 23.76 GiB/s | -0.1% | `~` | 3.704 ms | 1.41x | 887.56 µs |
| `column_flba16_split/read` | 4.481 ms ± 0.2% 13.95 GiB/s | 4.488 ms ± 0.1% 13.93 GiB/s | +0.2% | `~` | 43.685 ms | 9.73x | 893.50 µs |
| `column_flba2_split/read` | 1.893 ms ± 1.6% 33.02 GiB/s | 1.891 ms ± 0.8% 33.05 GiB/s | +0.1% | `~` | 202.922 ms | 107.31x | 861.73 µs |
| `column_float_split/read` | 1.955 ms ± 1.7% 31.97 GiB/s | 1.951 ms ± 1.5% 32.04 GiB/s | -0.2% | `~` | 2.592 ms | 1.33x | 899.90 µs |

- **Complexity cost:** +20 net lines in `src/encoding/byte_stream_split.rs` (`WordBlock` + `decode_byte_stream_split_words`), zero `unsafe`, zero heap allocations, and zero regression on `W <= 8` (`~`).

### `DenseBlock` test in `src/column/layout/blocks.rs` (16 KiB alignment — **reverted**)

Paired 6-round A/B batches testing `#[repr(align(16384))] struct DenseBlock([u8; DENSE_BLOCK_SIZE]);` against `stack-audit-after-split` (`9d0b336566`, tree `a759ea49aa`), copied from `cargo xtask report stack-audit-blocks-1.a stack-audit-blocks-1.b` and `stack-audit-blocks-2.a stack-audit-blocks-2.b` (scan drift `<= 0.1%`):

| Benchmark | `stack-audit-after-split` | With `DenseBlock` | Change | Verdict | `arrow-rs` | Speedup | `memcpy` floor |
|---|---|---|---|---|---|---|---|
| `column_float_split_nullable_half/read` | 4.596 ms ± 0.4% 13.60 GiB/s | 4.555 ms ± 0.3% 13.72 GiB/s | -0.9% | faster | 4.509 ms | 0.99x | 898.42 µs |
| `column_decimal16_nullable_half/read` | 4.489 ms ± 0.1% 13.92 GiB/s | 4.495 ms ± 0.2% 13.90 GiB/s | +0.2% | `~` | 24.632 ms | 5.48x | 886.59 µs |
| `column_int96_nullable_half/read` | 3.174 ms ± 0.2% 19.69 GiB/s | 3.184 ms ± 0.1% 19.63 GiB/s | +0.3% | slower | 4.506 ms | 1.42x | 890.72 µs |
| `column_double_alp_nullable_half/read` | 3.175 ms ± 0.2% 19.68 GiB/s | 3.166 ms ± 0.3% 19.74 GiB/s | -0.2% | `~` | 3.896 ms | 1.23x | 894.22 µs |
| `column_flba16_delta_prefix_nullable_half/read` | 8.632 ms ± 0.1% 7.24 GiB/s | 8.528 ms ± 0.1% 7.33 GiB/s | -1.2% | faster | 98.247 ms | 11.52x | 899.06 µs |
| `column_float_alp_nullable_half/read` | 5.518 ms ± 0.2% 11.33 GiB/s | 5.575 ms ± 0.1% 11.21 GiB/s | +1.0% | slower | 6.056 ms | 1.09x | 883.62 µs |
| `column_int64_delta_nullable_half/read` | 3.397 ms ± 0.1% 18.40 GiB/s | 3.397 ms ± 0.2% 18.40 GiB/s | +0.1% | `~` | 4.551 ms | 1.34x | 891.07 µs |

- **Why reverted:** Across the 7 `blocks.rs` workloads the result is a wash (`-1.2%`/`-0.9%` vs `+1.0%`/`+0.3%`), and a repeatability sweep across `PAD = 0, 4096, 8192, 10240, 16384` on `column_float_split_nullable_half/read` kept the same `~5%` placement spread (`4.557–4.794 ms`, `5.2%` spread with `DenseBlock` vs `4.601–4.849 ms`, `5.4%` unaligned). Disassembly of `decode_mixed_fixed_blocks::<4>` showed `#[repr(align(16384))]` forced a **~64 KiB (`0xf000 + 0xfa0`) stack frame with a 4 KiB guard-page probe loop** per call (`ActivePage::read` stayed untouched at `sub sp, sp, #0x260`). Reverted `src/column/layout/blocks.rs` to keep zero diff.

### `arrow-rs` column reference refresh (`2026-12-04`)

- Refreshed all 87 `column` entries (280 reference, decompression, scan, and `memcpy` floor benchmarks) sequentially across 13 batches under `9792c5053d` (`cargo xtask bench --reference --bench column`).
- Verified `cargo xtask status`: `ref column: 280 current; saved 2026-12-04 15:14:21 to 2026-12-04 16:27:17` (`0` stale, `0` missing, `0` noisy, clearing the prior noisy ALP entries from `2026-12-02`). `ref meta` (`32 STALE`) and `ref thrift` (`32 STALE`) from `2026-11-23` remain out of scope.

## `src/column/` cleanup (2026-12-07)

A behaviour-preserving restructure of `src/column/` before Step 4b: named units (entry, slot, value, row), one `ChunkPlan` per chunk, a step split into levels (`LevelsTarget`, written only by `levels.rs`) and values (`ValuesTarget`), the caller's buffers checked and sliced in `batch.rs`, one page-prepare sequence, and deprecated 1-bit `BIT_PACKED` levels read by `BitPackedMsb`. Production lines in `src/column/` stayed level (7,100 to 7,101).

**Measured.** Paired run `col-fix` (`.a` the pre-refactor snapshot `column-cleanup-base`,
commit 34598b0; `.b` this tree; 6 rounds, scan drift up to 1.2%), from `cargo xtask
report col-fix.a col-fix.b`: 15 faster, 9 slower, 215 `~`. Faster includes
`int32_small_pages/read` -4.2% (1.995 ms -> 1.905 ms); every slower entry was +0.1% to
+1.0% (`bool_rle_runs/read` +1.0%, `decimal5_dict/read` +0.9%,
`byte_array_delta_prefix_long/read_wide` +0.7%, `bool_nullable_half/read` and
`/read_wide` +0.5%, `flba16_dict/read` +0.5%, `decimal16_dict/read` +0.4%,
`int32_delta_sorted/read_wide` +0.2%, `decimal5_dict/read_wide_codes` +0.1%). The
confirming run `col-fix-confirm` over those entries (6 rounds, scan drift up to 2.2%,
`cargo xtask report col-fix-confirm.a col-fix-confirm.b`): 0 faster, 1 slower, 16 `~`;
none of the nine repeated, and the one slower, `byte_array_delta_prefix_long/read`
+2.3% (5.958 ms -> 6.143 ms), was `~` in `col-fix`. Recorded and left alone (under the
5% bar, no change targets it).

## Step 4b: repeated data (2026-12-09)

Measures the six repeated-column entries in `bench-support/src/columns.rs` (`list_int32_short`, `list_int32_long`, `list_int32_null_runs`, `list_byte_array_short`, `list_list_int32`, and `list_int32_short_v2_lz4_raw`).

**What the reference does.** In `benches/column.rs`, `arrow_read` / `arrow_read_wide` call `arrow-rs`'s low-level `read_records`, which decodes dense values and raw `Vec<i16>` definition and repetition levels **without** reconstructing 32-bit Arrow list offsets, packing ancestor/leaf validity bitmaps, or spreading values into Arrow slots. Parkay's `read` / `read_wide` produce all Arrow physical buffers in one pass (spread values, leaf validity bitmap, and every ancestor's validity bitmap and 32-bit offsets buffer — 2 ancestors on single-level lists, 4 ancestors on `list_list_int32`).

### Final measurements (`step4b-final`, `reference` refreshed 2026-12-09)

Copied from `cargo xtask report step4b-final --markdown` (commit `dc4fe2554b` + fuzz compile fix, tree `3738198d90`, 2026-12-09 16:41:57; every `arrow-rs` and floor result current from `reference-column.txt`, saved 2026-12-09 16:36:49):

| benchmark | `step4b-final` | `arrow-rs` | speedup | floor (`memcpy` / `decompress`) |
| --- | ---: | ---: | ---: | ---: |
| `column_list_byte_array_short/read` | 26.864 ms ±0.1% (2.33 GiB/s) | 74.478 ms | 2.77x | 880.49 µs (`memcpy`) |
| `column_list_byte_array_short/read_wide` | 26.222 ms ±0.1% (2.38 GiB/s) | 75.102 ms | 2.86x | 880.49 µs (`memcpy`) |
| `column_list_byte_array_short/scan` | 5.386 ms ±0.1% (11.60 GiB/s) | - | | |
| `column_list_int32_long/read` | 3.597 ms ±0.7% (17.38 GiB/s) | 5.155 ms | 1.43x | 887.60 µs (`memcpy`) |
| `column_list_int32_long/read_wide` | 3.712 ms ±0.2% (16.84 GiB/s) | 5.997 ms | 1.62x | 887.60 µs (`memcpy`) |
| `column_list_int32_long/scan` | 3.793 ms ±1.3% (16.48 GiB/s) | - | | |
| `column_list_int32_null_runs/read` | 7.093 ms ±0.4% (8.81 GiB/s) | 5.999 ms | 0.85x | 5.53 µs (`memcpy`, tiny value payload) |
| `column_list_int32_null_runs/read_wide` | 6.683 ms ±0.1% (9.35 GiB/s) | 6.044 ms | 0.90x | 5.53 µs (`memcpy`, tiny value payload) |
| `column_list_int32_null_runs/scan` | 60.71 µs ±0.2% (1029.52 GiB/s) | - | | |
| `column_list_int32_short/read` | 34.580 ms ±0.1% (1.81 GiB/s) | 21.035 ms | 0.61x | 921.48 µs (`memcpy`) |
| `column_list_int32_short/read_wide` | 34.193 ms ±0.1% (1.83 GiB/s) | 21.027 ms | 0.61x | 921.48 µs (`memcpy`) |
| `column_list_int32_short/scan` | 3.641 ms ±0.0% (17.17 GiB/s) | - | | |
| `column_list_int32_short/skip` | 1.553 ms ±0.1% (40.24 GiB/s) | 4.002 ms | 2.58x | - |
| `column_list_int32_short_v2_lz4_raw/read` | 35.296 ms ±0.1% (1.77 GiB/s) | 22.718 ms | 0.64x | 881.99 µs (`memcpy`) / 972.70 µs (`decompress`) |
| `column_list_int32_short_v2_lz4_raw/read_wide` | 34.974 ms ±0.1% (1.79 GiB/s) | 23.612 ms | 0.68x | 881.99 µs (`memcpy`) / 972.70 µs (`decompress`) |
| `column_list_int32_short_v2_lz4_raw/scan` | 3.630 ms ±0.0% (17.22 GiB/s) | - | | |
| `column_list_int32_short_v2_lz4_raw/skip` | 13.57 µs ±0.2% (4606.21 GiB/s) | 48.92 µs | 3.61x | - |
| `column_list_list_int32/read` | 26.900 ms ±0.4% (2.32 GiB/s) | 6.535 ms | 0.24x | 939.41 µs (`memcpy`) |
| `column_list_list_int32/read_wide` | 26.068 ms ±0.9% (2.40 GiB/s) | 6.335 ms | 0.24x | 939.41 µs (`memcpy`) |
| `column_list_list_int32/scan` | 3.852 ms ±0.0% (16.23 GiB/s) | - | | |

### Profiling breakdown (`cargo xtask profile --bench column --breakdown`)

Saved profiles: `step4b-list_int32_short`, `step4b-list_int32_long`, `step4b-list_int32_null_runs`, `step4b-list_byte_array_short`, `step4b-list_list_int32`, `step4b-list_int32_short_v2_lz4_raw`, and `step4b-list_int32_short-skip`.

| Entry / workload | `column::repeated` | `encoding::rle` + `column::levels` | Values / layout / `memmove` | Hottest functions |
| --- | ---: | ---: | ---: | --- |
| `list_int32_short/read` | 63.0% | 20.4% (11.9% rle, 8.5% levels) | 12.7% (8.4% spread, 4.3% libc) | `decode_repeated` 29.6%, `fill_blocks` 23.2%, `append_validity` 10.1%, `spread_branchless::<4>` 8.4%, `ByteRleDecoder::walk_partial_group` 7.8% |
| `list_int32_long/read` | 45.5% | 24.3% (14.4% rle, 9.9% levels) | 29.8% (29.2% `memmove`, 0.6% `memset`) | `decode_repeated` 38.9%, `_platform_memmove` 29.2%, `BitRleDecoder::decode_bits_uncounted` 10.6%, `RepetitionLevels::peek_repeated_run` 7.6% |
| `list_int32_null_runs/read` | 79.2% | 13.1% (5.5% rle, 7.6% levels) | 3.9% (`memset`) | `decode_repeated` 67.7% (bulk `fill_constant_offsets` + `BitCursor::push_repeated`), `fill_blocks` 7.4%, `decode_bits_uncounted` 4.2%, `append_validity` 4.1% |
| `list_byte_array_short/read` | 36.7% | 11.4% (7.3% rle, 4.1% levels) | 48.3% (36.6% `PlainCursor`, 7.8% `spread_offsets`, 3.9% libc) | `PlainCursor::decode_step` 36.6%, `decode_repeated` 17.7%, `fill_blocks` 12.2%, `spread_offsets_in_place` 7.8%, `append_validity` 6.7% |
| `list_list_int32/read` | 83.4% | 10.5% (levels; `rle` inlined) | 4.8% (`memmove`) | `decode_repeated` 66.1%, `append_validity` 15.9%, `RepetitionLevels::fill_block` 7.8%, `_platform_memmove` 4.7% |
| `list_int32_short_v2_lz4_raw/read` | 62.6% | 19.3% (11.1% rle, 8.2% levels) | 14.2% (7.2% spread, 7.0% libc) | `decode_repeated` 29.8%, `fill_blocks` 22.7%, `append_validity` 10.2%, `spread_branchless::<4>` 7.2%, `walk_partial_group` 6.7% |
| `list_int32_short/skip` | 0.2% | 77.7% (48.9% rle, 28.8% levels) | 0.0% (18.8% `page::skip_repetition_rows`) | `BitRleDecoder::fill_block` 36.5%, `skip_repetition_rows` 18.1%, `RepetitionLevels::peek_repeated_run` 15.3%, `RepetitionLevels::fill_block` 13.5% |

### Takeaways & future optimization candidates

- **Already ahead of `arrow-rs`:** long lists (`list_int32_long`: 1.43–1.62x faster, 17.38 GiB/s, 29.8% already in `memmove`), string lists (`list_byte_array_short`: 2.77–2.86x faster), V1 repeated skips (`list_int32_short/skip`: 2.58x faster, 40.24 GiB/s), and V2 repeated skips (`list_int32_short_v2_lz4_raw/skip`: 3.61x faster, header-only `num_rows`).
- **Where time goes on short and nested lists (`list_int32_short`, `list_list_int32`):** 63–83% of CPU time sits in `src/column/repeated/` (`decode_repeated`, `fill_blocks`, `append_validity`). Five profile-backed candidates are left as follow-ups (each > 30 LOC or cross-module, so not added speculatively during wrap-up):
  1. **Per-block mask caching across ancestors (`src/column/repeated/walk.rs`):** `blocks.slots(...)` and `blocks.definition.ge_mask(...)` are currently recomputed per attached buffer (up to 10+ `bytes_ge_mask_64` scans per 64-entry block on `list_list_int32` with 4 ancestors), even though adjacent ancestors share `starts_j` / `slots_j` masks.
  2. **2-bit bit-planes for `RepetitionLevels` (`src/column/levels/`):** `list_list_int32` (`repetition_level_max == 2`) unpacks 2-bit repetition levels through `LevelBlock::Bytes` (`RepetitionLevels::fill_block` is 7.8% of total time), whereas 2-bit bit-planes (as Step 4a uses for definition levels) answer `ge_mask` in one bitwise op.
  3. **Faster `compress_bits` (`src/primitives/bitmap.rs`):** scalar bit-by-bit `compress_bits` in `append_validity` is 10.1% on `list_int32_short` and 15.9% on `list_list_int32`.
  4. **Dense-parent `append_offsets` (`src/column/repeated/block.rs`):** short lists have ~32 set bits per 64-entry block in `masks.parents`, making the serial `isolate_lowest_one` + `count_ones` loop dominate `decode_repeated` (29.6% on `list_int32_short`, 66.1% on `list_list_int32`).
  5. **Skip `peek_repeated_run` during bit-packed runs (`src/column/repeated/walk.rs`, `src/column/page/`):** checking `peek_repeated_run` every 64-entry block adds 7.6% on `list_int32_long` and 15.3% on `list_int32_short/skip`.
