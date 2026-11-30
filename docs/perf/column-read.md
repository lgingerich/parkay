# Reading a column chunk: sketch and measurements

> **Status (2026-11-28):** the sketch below was written before the code. Its expectations are hypotheses until the "Measurements" section at the end confirms or corrects them, piece by piece as the reader is built. Measured so far: required and nullable flat fixed-width and `BYTE_ARRAY` columns, both PLAIN and dictionary-encoded (`RLE_DICTIONARY` / `PLAIN_DICTIONARY`, materialized values and narrow dictionary codes), V1 and V2, uncompressed and compressed with Snappy, Zstd, and LZ4 raw, with and without per-page CRC-32 checksums and UTF-8 validation. The design is in [`docs/subsystems/columns.md`](../subsystems/columns.md).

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

The corpus is in `bench-support/src/columns.rs` and grows with the reader. Built so far: `int32` and `int32_small_pages` (required, PLAIN, uncompressed), `int32_snappy` and `int32_snappy_random`, `int32_zstd` and `int32_zstd_random`, `int32_lz4_raw` and `int32_lz4_raw_random`, CRC-stamped `int32_crc` and `int32_lz4_raw_crc`; nullable flat fixed-width `int32_nullable_none`, `int32_nullable_sparse`, `int32_nullable_half`, `int32_nullable_dense`, `int64_nullable_half`, and `int32_nullable_v2_lz4_raw`; PLAIN `BYTE_ARRAY` `byte_array_short`, `byte_array_const`, `byte_array_long`, `byte_array_utf8`, `byte_array_nullable_half`, and `byte_array_short_lz4_raw`; and dictionary-encoded `int32_dict_pow2`, `int32_dict_nonpow2`, `int32_dict_large`, `int32_dict_nullable_half`, `byte_array_dict_short`, and `byte_array_dict_nullable_half`. Four entries measured below were later removed as duplicates (see "Corpus pruned" at the end).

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
