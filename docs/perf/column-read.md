# Reading a column chunk: sketch and measurements

> **Status (2026-11-27):** the sketch below was written before the code. Its expectations are hypotheses until the "Measurements" section at the end confirms or corrects them, piece by piece as the reader is built. Measured so far: required PLAIN values, uncompressed and compressed with Snappy, Zstd, and LZ4 raw, with and without per-page CRC-32 checksums. Everything else is still a hypothesis. The design is in [`docs/subsystems/columns.md`](../subsystems/columns.md).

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

The corpus is in `bench-support/src/columns.rs` and grows with the reader. Built so far: `int32`, `int64`, and `int32_small_pages` (required, PLAIN, uncompressed), `int32_snappy` and `int32_snappy_random`, `int32_zstd` and `int32_zstd_random`, `int32_lz4_raw` and `int32_lz4_raw_random`, and CRC-stamped `int32_crc`, `int32_lz4_raw_crc`, and `int32_zstd_crc`. Planned, each written by arrow-rs outside the timed region: V1 and V2 pages; nulls at none, sparse, half, and dense; dictionaries that fill a power-of-two width and that do not, in cache and out of it; short and long strings.

## Measurements

M3 Max, release build, `cargo xtask bench --bench column`. Numbers are copied from `cargo xtask report`; baselines are named. Every entry decodes 64 MiB of values in batches of 8,192 rows into one reused buffer.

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
- **This is left as it is.** Writers cap a page at about 1 MiB or 20,000 rows, so the per-page cost is spread over 20,000 rows or more: two thousandths of a nanosecond a row. `int32_small_pages` is twenty times denser in headers than that on purpose. A decoder that matches the header's usual bytes directly would cut most of the 40 ns, as `try_fold_short_i32_triple_list` did for encoding statistics; it is worth writing only if a profile of a realistic file shows page headers.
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
