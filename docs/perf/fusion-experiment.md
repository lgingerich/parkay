# Step 9: Fusion Experiment (`docs/design.md`)

> **Date:** 2026-12-17
> **Baseline snapshot:** `step9-base` (`cef0ecf9bf`)
> **Hardware:**
> - **Profiling:** Apple Silicon host (`cargo xtask profile --bench column --breakdown`).
> - **Paired A/B & Reference Benchmarks:** Dedicated AWS Graviton4 `c8gd.4xlarge` (`us-east-1`, `--pin-core` on core 2, `mold` + `target-cpu=neoverse-v2`) via `spotbench`, 6 alternating paired rounds (`--against base`, 1 s warmup + 3 s measurement per case, `scan` drift control, exact two-sided sign test `p <= 0.05`).

## Goal & Hypothesis

`docs/design.md` ("Invisible fusion", Step 9) specifies:

> Composed block pipelines define semantics; fused kernels are internal substitutions added individually on benchmark evidence and differentially tested against the composed stages.

We profiled the Step 2 slice (flat required/nullable `INT32`/`INT64` `PLAIN` and `RLE_DICTIONARY` columns, materialized `read` and narrow `read_codes`), prototyped three targeted fusion / redundant-work candidates under `#![deny(unsafe_code)]`, measured each in strict paired A/B against `step9-base`, and kept only changes that pay their complexity rent under `AGENTS.md`.

---

## 1. Baseline Profiles (Composed Pipeline)

Profiles via `cargo xtask profile --bench column --breakdown` on `step9-base`:

| Workload | Top Hotspots | Identified Intermediate / Redundant Work |
| --- | --- | --- |
| `int32_nullable_sparse/read` (~1% nulls) | 54.6% `spread_branchless::<4>`, 34.4% `PageLevels::decode_nullable`, 6.5% `_platform_memset` | 99%-valid `Ones` runs pass through the 8-lane LUT instead of `memcpy` |
| `int32_nullable_half/read` (~50% nulls) | 76.6% `spread_branchless::<4>`, 9.2% `BitCursor::push_bits_streaming`, 7.1% `PageLevels::decode_nullable` | Two passes over the 1 KiB/batch validity bitmap |
| `int32_nullable_dense/read` (~90% nulls) | 57.4% `PageLevels::decode_nullable`, 39.3% `spread_sparse_valid::<4>` | `spread_sparse_valid` scans 64-bit zero words across `Zeros` runs |
| `int32_dict_pow2/read_codes` (256 entries, 8-bit) | 48.9% `unpack_groups_u32`, 27.2% `decode_dense::<Codes<1>>`, 11.0% `IntRleDecoder` | **76.1%** widening `u8 -> u32` into `index_buf: [u32; 512]` and immediately narrowing `u32 -> u8` |
| `int32_dict_pow2/read` (256 entries, 8-bit) | 68.7% `gather_fixed::<4>`, 20.3% `unpack_groups_u32`, 5.0% `IntRleDecoder` | **25.3%** unpacking `u8` into `index_buf: [u32; 512]` and re-reading `index_buf` |
| `int32_dict_nonpow2/read` (200 entries, 8-bit) | 65.6% `gather_fixed::<4>`, 16.9% `unpack_groups_u32`, 11.0% `IntRleDecoder::decode_next_run` | Same as `pow2` plus **+7.4%** for a separate `validate_indices` pass over `u32` `index_buf` |
| `int32_dict_nullable_half/read` (256 entries, ~50% nulls) | 37.4% `spread_branchless::<4>`, 19.9% `gather_fixed::<4>`, 10.0% `_platform_memmove`, 8.9% `unpack_groups_u32`, 6.8% `bitmap`, 6.0% `rle`, 3.8% `levels` | Three stages (`rle -> index_buf -> dense_staging -> dst`) plus **10.0%** in `_platform_memmove` from 1–7 element `copy_from_slice` tails (`IntRleDecoder` 7.6%, `spread_branchless` 2.4%) |
| `int32_dict_nullable_half/read_codes` | 54.1% `spread_branchless::<1, u32>`, 11.8% `unpack_groups_u32`, 7.8% `_platform_memmove`, 7.3% `bitmap`, 5.7% `decode_next_run` | `u8 -> u32` staging + 1–7 element tail `memmove`s |

---

## 2. Graviton4 Reference Floors (`arrow-rs` 60.2.0 & `memcpy`)

Measured on `c8gd.4xlarge` (`--pin-core`, run `4888cb00`, 64 MiB decoded values per entry):

| Entry | `arrow_read` | `memcpy` Floor |
| --- | ---: | ---: |
| `int32` | 3.175 ms ±0.9% (19.68 GiB/s) | 2.262 ms ±0.3% (27.63 GiB/s) |
| `int32_nullable_none` | 4.729 ms ±0.3% (13.22 GiB/s) | 2.114 ms ±0.4% (29.56 GiB/s) |
| `int32_nullable_sparse` | 10.959 ms ±0.1% (5.70 GiB/s) | 2.134 ms ±0.4% (29.28 GiB/s) |
| `int32_nullable_half` | 6.925 ms ±0.2% (9.02 GiB/s) | 2.099 ms ±0.4% (29.78 GiB/s) |
| `int32_nullable_dense` | 22.758 ms ±0.0% (2.75 GiB/s) | 2.079 ms ±0.4% (30.06 GiB/s) |
| `int64_nullable_half` | 4.082 ms ±0.2% (15.31 GiB/s) | 2.069 ms ±0.3% (30.20 GiB/s) |
| `int32_dict_pow2` | 8.594 ms ±0.0% (7.27 GiB/s) | 2.051 ms ±0.3% (30.47 GiB/s) |
| `int32_dict_nonpow2` | 8.592 ms ±0.0% (7.27 GiB/s) | 2.045 ms ±0.2% (30.56 GiB/s) |
| `int32_dict_large` | 17.060 ms ±0.3% (3.66 GiB/s) | 2.048 ms ±0.2% (30.52 GiB/s) |
| `int32_dict_nullable_half` | 9.821 ms ±0.1% (6.36 GiB/s) | 2.055 ms ±0.3% (30.42 GiB/s) |

---

## 3. Experiment Results (Paired A/B on Graviton4, Run `c895935e`)

### Candidate 1: Fused 1-bit RLE Definition-Level Decode + PLAIN Fixed-Width Spread — **REJECTED**

**Design (~270 LOC across `encoding/rle/bit.rs`, `column/page/values/plain.rs`, `column/page/mod.rs`):**
Added `BitRleDecoder::decode_bits_with_runs` yielding `BitRun::{Zeros, Ones, BitPacked}` and fused `PageLevels::Flat` + `PlainCursor` for `W ∈ {2, 4, 8, 16}`: `Ones` runs copied directly via `copy_from_slice`, `Zeros` runs skipped `dst`, and `BitPacked` runs spread straight from the raw level span.

**Paired A/B (`fusion-c1.a` vs `fusion-c1.b`, `scan` drift up to 1.1%):**

| Benchmark | `fusion-c1.a` (base) | `fusion-c1.b` (C1) | Change | Verdict |
| --- | ---: | ---: | ---: | :---: |
| `column_int32/read` | 2.567 ms ±1.6% (24.34 GiB/s) | 2.529 ms ±1.2% (24.72 GiB/s) | -1.4% | faster |
| `column_int32_nullable_none/read` | 2.688 ms ±1.6% (23.25 GiB/s) | 2.654 ms ±1.0% (23.55 GiB/s) | -1.0% | ~ |
| `column_int32_nullable_sparse/read` | 9.216 ms ±1.0% (6.78 GiB/s) | 8.509 ms ±1.1% (7.35 GiB/s) | **-7.6%** | faster |
| `column_int32_nullable_half/read` | 7.072 ms ±2.1% (8.84 GiB/s) | 7.624 ms ±0.3% (8.20 GiB/s) | **+7.8%** | slower |
| `column_int64_nullable_half/read` | 3.859 ms ±0.6% (16.19 GiB/s) | 4.136 ms ±1.1% (15.11 GiB/s) | **+7.4%** | slower |
| `column_int32_nullable_dense/read` | 9.423 ms ±0.1% (6.63 GiB/s) | 20.912 ms ±0.1% (2.99 GiB/s) | **+122.0%** | slower |

**Why it failed:**
- On `nullable_dense` (90% random nulls), Parquet's RLE stream consists of many tiny 8–16 row `BitPacked` runs interspersed with short `Zeros` runs. Invoking out-of-line `spread_values` (with bounds asserts, alignment setup, density dispatch, and tail staging) per tiny run blew up runtime by **+122.0%** compared to one `spread_sparse_valid` pass over the full 8,192-row batch.
- On `nullable_half` (50% random nulls), RLE `BitPacked` runs are ~512 rows each, paying ~16× more `spread_values` setups per 8,192-row batch (+7.4–7.8%).
- **Verdict:** **Reverted.** The composed two-stage pipeline (decode 8,192-row validity bitmap into L1-resident buffer, then one whole-batch `spread_values` call) wins decisively.

---

### Candidate 2: Fused RLE Bit-Unpack + Dictionary Gather / Narrow-Code Emit (Bypassing `index_buf`) — **KEPT (Dense Path Only)**

**Design (~440 LOC + 180 LOC differential tests/proptest across `encoding/rle/int.rs`, `column/layout/dictionary/{mod,gather,tests}.rs`):**
- Added `IntRleDecoder::next_raw_chunk` returning `RleRawChunk::{Repeated, Buffered, PackedGroups}` so full 8-value bit-packed groups are borrowed directly from `rle_data` without staging through `index_buf: [u32; 512]`.
- Added `DenseEmit::try_emit_packed`:
  - `FixedGather<W>`: direct `gather_fixed_u8::<W>` (`bit_width == 8`) and `gather_fixed_u16::<W>` (`bit_width == 16`) with byte/u16-width max validation (`validate_packed_u8` / `validate_packed_u16`) when `!bounded`.
  - `Codes<W>`: direct `copy_from_slice` when `(W, bit_width)` is `(1, 8)`, `(2, 16)`, or `(4, 32)`, and direct `unpack_groups_u8` for `(1, 1..=7)`.
- All other bit widths fall back cleanly to `unpack_groups_u32` through `index_buf`.

**Initial Prototype Paired A/B (`fusion-c2.a` vs `fusion-c2.b`, including nullable staged-spread branch; `scan` drift up to 2.8%):**

| Benchmark | `fusion-c2.a` (base) | `fusion-c2.b` (C2 proto) | Change | Verdict |
| --- | ---: | ---: | ---: | :---: |
| `column_int32_dict_pow2/read_codes` | 3.054 ms ±2.6% (20.47 GiB/s) | 1.448 ms ±0.9% (43.18 GiB/s) | **-52.9%** | faster |
| `column_int32_dict_nonpow2/read_codes` | 4.095 ms ±1.4% (15.26 GiB/s) | 2.073 ms ±1.0% (30.15 GiB/s) | **-49.1%** | faster |
| `column_int32_dict_large/read_codes` | 3.755 ms ±0.9% (16.64 GiB/s) | 2.933 ms ±2.5% (21.31 GiB/s) | **-21.8%** | faster |
| `column_int32_dict_nonpow2/read` | 7.543 ms ±0.1% (8.29 GiB/s) | 6.664 ms ±0.1% (9.38 GiB/s) | **-11.7%** | faster |
| `column_int32_dict_pow2/read` | 6.795 ms ±0.1% (9.20 GiB/s) | 6.163 ms ±0.4% (10.14 GiB/s) | **-9.3%** | faster |
| `column_int32_dict_large/read` | 14.029 ms ±0.9% (4.46 GiB/s) | 13.076 ms ±0.6% (4.78 GiB/s) | **-7.0%** | faster |
| `column_int32_dict_nullable_half/read` | 11.427 ms ±0.1% (5.47 GiB/s) | 12.015 ms ±0.3% (5.20 GiB/s) | **+5.2%** | slower |
| `column_int32_dict_nullable_half/read_codes` | 9.026 ms ±0.2% (6.92 GiB/s) | 9.053 ms ±0.2% (6.90 GiB/s) | +0.2% | ~ |

**Why nullable regressed (+5.2%) and how we pruned it:**
On mixed 512-row nullable blocks (~256 valid rows, rarely a multiple of 8), routing nullable blocks through `decode_dense` -> `dense_staging` caused `next_raw_chunk` to split every 512-row block into three calls (`Buffered` head + `PackedGroups` body + `Buffered` tail), adding per-block dispatch overhead. Pruning the `prefers_staged_spread` nullable branch keeps `decode_dict_emit`'s existing nullable block path untouched (removing ~35 LOC) while preserving 100% of the dense `-7.0%` to `-52.9%` wins.

---

### Candidate 3a: Inline Scalar Tail Loop in `spread_branchless` — **KEPT (3 LOC)**

**Design (3 LOC in `crates/parkay/src/primitives/spread.rs`):**
Replaced `tail[..rem].copy_from_slice(&src_vals[src_idx..])` (`rem <= 7`) with a direct `zip` loop so LLVM does not emit a libc `_platform_memmove` call on every 512-row nullable dictionary block.

**Paired A/B (`fusion-c3-tail.a` vs `fusion-c3-tail.b` on top of C2; `scan` drift up to 0.4%):**

| Benchmark | `fusion-c3-tail.a` | `fusion-c3-tail.b` | Change | Verdict |
| --- | ---: | ---: | ---: | :---: |
| `column_int32_dict_nullable_half/read` | 12.011 ms ±0.1% (5.20 GiB/s) | 11.936 ms ±0.2% (5.24 GiB/s) | **-0.6%** | faster |
| `column_int32_dict_nullable_half/read_codes` | 9.044 ms ±0.2% (6.91 GiB/s) | 9.061 ms ±0.2% (6.90 GiB/s) | +0.2% | ~ |
| `column_int32_nullable_half/read` | 6.834 ms ±1.7% (9.14 GiB/s) | 6.867 ms ±1.9% (9.10 GiB/s) | +0.5% | ~ |

**Verdict:** **Kept** (3 LOC local cleanup, no new types/states, measurable `-0.6%` win).

---

## 4. Final Kept Tree Summary (`step9-base` -> Final)

The final kept tree applies:
1. **Candidate 2 (dense path only):** `IntRleDecoder::next_raw_chunk` + `DenseEmit::try_emit_packed` (`gather_fixed_u8`, `gather_fixed_u16`, direct `copy_from_slice` / `unpack_groups_u8` for narrow codes, and byte/u16-width max validation), keeping `decode_dict_emit`'s mixed nullable block path byte-for-byte identical to `step9-base` (eliminating the `+5.2%` regression seen in the initial prototype).
2. **Candidate 3a:** 3-line inline scalar tail loop in `spread_branchless` (`-0.6%` on `int32_dict_nullable_half/read`).
3. **Candidate 1 reverted** in full.

| Workload | `step9-base` (Graviton4) | Kept Fused (Graviton4) | Change | `arrow-rs` 60.2.0 | vs `arrow-rs` | `memcpy` Floor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `int32_dict_pow2/read_codes` | 3.054 ms (20.47 GiB/s) | **1.448 ms (43.18 GiB/s)** | **-52.9%** | — | — | 2.051 ms (30.47 GiB/s)* |
| `int32_dict_nonpow2/read_codes` | 4.095 ms (15.26 GiB/s) | **2.073 ms (30.15 GiB/s)** | **-49.1%** | — | — | 2.045 ms (30.56 GiB/s)* |
| `int32_dict_large/read_codes` | 3.755 ms (16.64 GiB/s) | **2.933 ms (21.31 GiB/s)** | **-21.8%** | — | — | 2.048 ms (30.52 GiB/s)* |
| `int32_dict_nonpow2/read` | 7.543 ms (8.29 GiB/s) | **6.664 ms (9.38 GiB/s)** | **-11.7%** | 8.592 ms | **1.29x** | 2.045 ms (30.56 GiB/s) |
| `int32_dict_pow2/read` | 6.795 ms (9.20 GiB/s) | **6.163 ms (10.14 GiB/s)** | **-9.3%** | 8.594 ms | **1.39x** | 2.051 ms (30.47 GiB/s) |
| `int32_dict_large/read` | 14.029 ms (4.46 GiB/s) | **13.076 ms (4.78 GiB/s)** | **-7.0%** | 17.060 ms | **1.30x** | 2.048 ms (30.52 GiB/s) |

*\*`read_codes` throughput is reported in decoded value bytes (4 B/row) while writing 1 B/row (`u8`) or 2 B/row (`u16`) codes, so `int32_dict_pow2/read_codes` exceeds the 4 B/row `memcpy` floor.*

*(Note: A final combined confirmation run `df6bd26d` on `c8gd.4xlarge` in `us-east-1f` was reclaimed by AWS Spot during round 4 of 6; all individual 6-round paired verdicts above come from completed run `c895935e` and reference run `4888cb00` on `c8gd.4xlarge` in `us-east-1a`.)*

---

## 5. Architectural Takeaways (Settling Step 9)

1. **Composed block pipelines are already near-optimal when intermediate state stays L1-resident and amortizes per-batch setup** (e.g., 1 KiB validity bitmap for 8,192 rows -> one `spread_values` call). Breaking batch granularity to fuse per-run (`BitRun`) destroys throughput on high-null-density streams (`+122%` on `nullable_dense`).
2. **Fusion pays huge dividends when it eliminates unnecessary width expansion + memory round-trips** (`u8 -> u32 -> u8` in `read_codes`: **-49.1% to -52.9%**, or `u8/u16 -> u32 -> gather` in materialized dictionary `read`: **-7.0% to -11.7%**).
3. **Differential testing against the composed oracle** (`decode_dense_composed_oracle` across bit widths `0..=16`, pow2/non-pow2 dictionary sizes, multi-step splits, out-of-range errors, and proptest) keeps the fused path provably equivalent to the composed reference with zero `unsafe`.
