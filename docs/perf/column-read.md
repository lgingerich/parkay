# Reading a column chunk: sketch and measurements

> **Status (2026-11-25):** the sketch below was written before the code. Its expectations are hypotheses until the "Measurements" section at the end confirms or corrects them, piece by piece as the reader is built. Measured so far: required PLAIN uncompressed values. Everything else is still a hypothesis. The design is in [`docs/subsystems/columns.md`](../subsystems/columns.md).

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

The corpus is in `bench-support/src/columns.rs` and grows with the reader. Built so far: `int32`, `int64`, and `int32_small_pages`, all required, PLAIN, and uncompressed. Planned, each written by arrow-rs outside the timed region: codecs (none, Snappy, Zstd, LZ4 raw); V1 and V2 pages; nulls at none, sparse, half, and dense; dictionaries that fill a power-of-two width and that do not, in cache and out of it; short and long strings.

## Measurements

M3 Max, release build, `cargo xtask bench --bench column`. Numbers are copied from `cargo xtask report`; baselines are named. Every entry decodes 64 MiB of values in batches of 8,192 rows into one reused buffer.

### The walking skeleton: required PLAIN uncompressed values (2026-11-25)

Baseline `col-skel1`, against the reference saved the same day.

| Entry | `memcpy` | `read` | `arrow_read` | `skip` | `arrow_skip` |
|---|---|---|---|---|---|
| `int32` (pages of about 1 MiB) | 894.54 µs | 957.79 µs | 2.021 ms | 31.66 µs | 110.13 µs |
| `int64` (pages of about 1 MiB) | 919.84 µs | 934.85 µs | 1.571 ms | 16.29 µs | 55.50 µs |
| `int32_small_pages` (pages of 1,024 rows) | 997.95 µs | 1.755 ms | 5.480 ms | 620.49 µs | 3.121 ms |

- **Pages of ordinary size read at the copy floor.** `read` is 1.6% (`int64`) and 7.1% (`int32`) above `memcpy`. The floor itself moves by more than that from run to run: the three `memcpy` rows do the same work and differ by 12%. `memcpy` is saved with the reference, not in the run it is compared with, so a gap this small is not resolved.
- **Finding a page costs about 40 ns.** `int32_small_pages` has 16,384 pages; `skip` reads only their headers and takes 620.49 µs, which is 38 ns a page. `read` there is `memcpy` plus 46 ns a page. That is the Thrift walk over a header of about 19 bytes, and a new cache line for each.
- **This is left as it is.** Writers cap a page at about 1 MiB or 20,000 rows, so the per-page cost is spread over 20,000 rows or more: two thousandths of a nanosecond a row. `int32_small_pages` is twenty times denser in headers than that on purpose. A decoder that matches the header's usual bytes directly would cut most of the 40 ns, as `try_fold_short_i32_triple_list` did for encoding statistics; it is worth writing only if a profile of a realistic file shows page headers.
- **Rejected:** `#[inline]` on `read_encoding`, the one call left in the header decoder, which a profile put at 7.8% of `skip`. Paired run `col-inl1`: `read` +0.7%, `skip` +0.2%, both within noise.
