# Hot-path dependency evaluations

Third-party crates for hot-path primitives were chosen by benchmarking candidates on real Parquet page data on one Apple Silicon machine (the comparison harnesses were throwaway and are not in this repository). Rule applied: a C-backed library is acceptable where its advantage is clear; pure Rust is preferred where performance is roughly level.

Each crate is added to `Cargo.toml` only when the code that needs it is built. Codecs sit behind one internal interface so any choice can be swapped without touching callers.

| Need | Choice | Basis |
|---|---|---|
| Zstd | `zstd` (`libzstd`) | Paired 6-round benchmarks on `int32_zstd` and `int32_zstd_random` ([`column-read.md`](column-read.md)) beat pure-Rust `zrip` 0.8.25 by 13–14% on compressible pages (1.03x vs arrow-rs instead of 0.89x) and 2.51x on incompressible `read_wide`, because `libzstd` decompresses directly into a caller `&mut [u8]` slice with a reused `DCtx`. |
| Snappy | `snap` | The C++ library was moderately faster, but needs a vendored build and feeds untrusted input to C++. Note: `snap` has no `[MaybeUninit<u8>]` API (writes into a reused initialized slice). Revisit if profiles show Snappy decode matters. |
| LZ4 | `lzzzz` (`liblz4`) | Paired 6-round benchmarks on `int32_lz4_raw` and `int32_lz4_raw_random` ([`column-read.md`](column-read.md)) beat `lz4_flex` default/pointer mode by 27.5–27.6% on compressible pages (~41–42% faster than `lz4_flex` `safe-decode`) and 21.8% on incompressible `read_wide` (50.09 GiB/s). Uses `LZ4_decompress_safe` (full bounds checking) with plain C compiled via `cc`, matching `zstd-sys`. |
| Gzip | `libdeflater` (libdeflate) | Paired 6-round benchmarks on `int32_gzip`, `byte_array_short_gzip`, and `int32_gzip_random` ([`column-read.md`](column-read.md)) beat pure-Rust `zlib-rs` 0.6.9 by 38–43% on compressible pages and 12% on incompressible `read_wide`. C `zlib-ng` was 16–17% slower than `zlib-rs` on compressible `INT32` pages and needs `cmake`. Plain C compiled via `cc`. Its safe API does not return the input bytes read, so the rare page of several gzip members is split by searching for each member's trailer. |
| Brotli | `brotli-decompressor` | Pure Rust. Paired 6-round benchmarks on `int32_brotli`, `byte_array_short_brotli`, and `int32_brotli_random` ([`column-read.md`](column-read.md)): Google's C decoder (`brotlic` 0.8.4) was 5–9% slower on compressible pages, and the crate's `unsafe` feature was level or slower. The decoder's buffers are reused across pages through its `Allocator` trait, which is 54–55% faster on incompressible pages than its default allocator. |
| UTF-8 validation | `simdutf8` | Level with the C++ library and several times faster than `std` in bulk. |
| Dictionary hashing | `foldhash` with `hashbrown` | Fastest or level on real columns, and robust on adversarial integer patterns where simpler hashes collapsed. |
| CRC-32 | `crc32fast` | Zero runtime deps; quick paired 6-round benchmark on `int32_crc` ([`column-read.md`](column-read.md)) beat `crc-fast 1.10.0` by 16–17% end to end (110–121 GiB/s marginal CRC rate; 1.5–2.3% overhead on LZ4 raw, ~0% on Zstd). |
| Explicit SIMD *(only if justified by profiles)* | `fearless_simd` | Chosen directly for safe dispatch, portable vectors, and safe intrinsics; verify exact operation coverage if/when explicit SIMD is needed. |

Chosen without a comparison (off the hot path or rarely used): `xxhash-rust` for Bloom filters (algorithm fixed by the Parquet spec).
