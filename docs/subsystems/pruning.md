# Pruning subsystem (`src/pruning/`)

Architectural rationale and contracts for Parkay's page-index decoders, Bloom filter decoder, and single-column pruning engine. For module boundaries and repo-wide invariants, see `ARCHITECTURE.md`; for file layout, see `src/pruning/mod.rs`.

## Scope and boundary

`src/pruning/` is a Layer 3 sans-I/O subsystem that consumes `metadata`'s public API and `thrift`'s compact reader. It intentionally owns only single-column metadata pruning:

- **In scope (Step 5a):** Decoding `OffsetIndex`, `ColumnIndex`, and Split-Block Bloom Filters (`BloomFilterHeader` + `BloomFilter`), and evaluating closed single-column [`Predicate`]s against row-group [`Statistics`], page-level `ColumnIndex`/`OffsetIndex` pairs, and Bloom filters via [`ColumnPruner`].
- **Out of scope here:** Bitmask row selection and selection-aware page/dictionary/run decoding belong to Step 5b (`src/column/`); multi-column boolean trees, range coalescing, and I/O scheduling belong to the reference scanner (Step 7b) or host query engine.

## Wire decoders

All decoders enforce `Limits` (`page_index_size_max` and `bloom_filter_size_max`) before allocating, reject malformed or duplicate Thrift fields with `IndexError`, skip unknown fields cleanly, and leave caller buffers empty on error while preserving capacity.

- **`OffsetIndex` (`offset_index.rs`):** Caller-owned reusable buffer of `PageLocation`s and optional `unencoded_byte_array_data_bytes`. Validates positive `compressed_size`, non-overlapping monotonic file offsets (checked against `u64` overflow), strictly increasing `first_row_index < row_group_row_count`, and matching optional list length. `page_row_range(page, row_group_row_count)` returns `None` when out of range.
- **`ColumnIndex` (`column_index.rs`):** Caller-owned reusable buffers storing `min_values` and `max_values` in flat contiguous byte slabs (`ValueSlab`: one `Vec<u8>` plus `Vec<u32>` offsets) rather than `Vec<Vec<u8>>`, eliminating per-page heap allocations across chunks. Validates `BoundaryOrder`, matching list lengths across `null_pages`, `min_values`, `max_values`, and optional `null_counts`/`nan_counts` (non-negative), and skips histogram fields (`6`–`7`).
- **`BloomFilterHeader` & `BloomFilter` (`bloom.rs`):** Zero-copy, zero-allocation SBBF prober borrowing `&[[u8; 32]]` directly from the caller's slice and hashing with `XXH64` (seed 0). Only `BLOCK` + `XXHASH` + `UNCOMPRESSED` unions (variant `1`) are supported; other variants return `IndexError::Unsupported`. `BloomFilterHeader::decode` validates `numBytes` (non-zero multiple of 32) and enforces `header_size + bitset_size <= limits.bloom_filter_size_max()`. For Parquet `< 2.10` files that omit `bloom_filter_length` in column metadata, callers decode a small prefix with `BloomFilterHeader::decode`, read `total_size()`, fetch the remaining bytes, and construct the filter with `BloomFilter::decode`.

## Predicate vocabulary and float semantics

`Predicate` is a closed single-column set: `Eq`, `NotEq`, `Lt`, `LtEq`, `Gt`, `GtEq`, `Between { low, high }`, `In(&[Value])`, `IsNull`, `IsNotNull`, plus string-pattern and ASCII case-insensitive predicates (`StartsWith`, `EndsWith`, `Contains`, `Like`, `EqIgnoreAsciiCase`, `NotEqIgnoreAsciiCase`, `InIgnoreAsciiCase`). `Value` carries raw Parquet physical values (`Boolean`, `Int32`, `Int64`, `Float`, `Double`, `ByteArray`, `FixedLenByteArray`, `Int96`).

Every pruning method returns a three-valued `PruneResult`:
- `Exclude`: guaranteed zero rows match.
- `AllMatch`: guaranteed every row in the unit matches (never returned by `prune_bloom`).
- `MayMatch`: conservative fallback whenever soundness cannot be proved.

**IEEE 754 / SQL semantics:** `NaN` is never equal to or ordered against any value, including itself (`Eq`/`Lt`/`LtEq`/`Gt`/`GtEq`/`Between` against `NaN` are `Exclude`, `NotEq(NaN)` is `AllMatch` on non-null rows). `+0.0 == -0.0`; Bloom filter probes for `0.0` or `-0.0` (including `FLOAT16`) probe both zero bit patterns so a `-0.0` filter never drops a `+0.0` query. `prune_bloom` short-circuits `Predicate::In` sets larger than 100 values to `MayMatch` and does not exclude `BOOLEAN` or variable-width `BYTE_ARRAY` decimals (whose unpadded/padded byte representations are not unique).

## Statistics trust rules (`trust.rs` & `stats.rs`)

Silent row drops are worse than errors: every check fails closed to `PruneResult::MayMatch` whenever column order, writer version, bound width, or null/NaN metadata cannot prove soundness. `ColumnPruner::new(node, column_order, created_by)` precomputes the trust policy once per leaf column:

- **`column_orders`:** Modern `min_value`/`max_value` and `ColumnIndex` bounds require a recognized `ColumnOrder`:
  - `TypeDefined`: signed/unsigned `INT32`/`INT64` per `LogicalType::Integer`, unsigned lexicographic bytes for `BYTE_ARRAY`/`FIXED_LEN_BYTE_ARRAY` (`String`, `Enum`, `Json`, `Bson`, `Uuid`, raw), signed big-endian two's-complement comparison for `DECIMAL` bytes (zero-alloc across varying widths), `FLOAT`/`DOUBLE`/`FLOAT16` under type-defined order, and `None` (untrusted) for `INT96`, `Interval`, `Unknown`, `Geometry`, `Geography`, `File`, and unrecognized logical types.
- **Geospatial bounding-box pruning (`prune_row_group_bbox`):** `Geometry` and `Geography` columns are never pruned with standard `Statistics` byte bounds; instead `ColumnPruner::prune_row_group_bbox` evaluates a query `BoundingBox` against `GeospatialStatistics::bbox` (with antimeridian wraparound `xmin > xmax` and `±180°` seam touching on `Geography` only), returning `Exclude` or `MayMatch` (never `AllMatch`) and failing closed on any `NaN`, inverted axis, non-finite wraparound, or missing bbox.
  - `Ieee754Total`: `FLOAT`, `DOUBLE`, and 2-byte `FLOAT16` under IEEE 754 `totalOrder` (`-NaN < -Inf < ... < -0.0 < +0.0 < ... < +Inf < +NaN`).
  - `Int96Timestamp`: chronological `INT96` comparison (signed 32-bit LE Julian day, then signed 64-bit LE nanoseconds-in-day).
  - Missing or `Unrecognized` `column_order` disables modern bound pruning (null predicates still work).
- **Deprecated `min`/`max` & `created_by`:** Legacy `Statistics.min`/`max` used signed comparison only, so they are trusted solely for `BOOLEAN`, signed `INT32`/`INT64` (including `Date`/`Time`/`Timestamp`), and plain `FLOAT`/`DOUBLE`—never for unsigned integers, byte arrays, `DECIMAL`, `FLOAT16`, or `INT96`. Files written by `parquet-mr < 1.8.0` (including `1.8.0` prereleases or unversioned `parquet-mr`) ignore deprecated bounds altogether.
- **Truncated bounds:** When `min_is_exact == Some(false)` or `max_is_exact == Some(false)`, bounds remain valid outer envelopes for `Exclude`, `Lt`/`Gt`, and `Between`, but never prove a singleton (`min == max == x` stays `MayMatch` for `Eq`/`NotEq`).
- **Repeated columns:** On columns with `repetition_level_max > 0`, `null_count` counts leaf slots rather than top-level rows, so `null_count == row_count` is never used to infer all-null or non-null counts (explicit `ColumnIndex::is_null_page` remains valid).
- **Floating-point NaNs and `±0.0`:** Under `TypeDefined`, NaN bounds are dropped and NaNs are assumed possible unless `nan_count == Some(0)` (so `AllMatch` on `Eq`/`Lt`/etc. and `Exclude` on `NotEq` downgrade to `MayMatch` when NaNs may exist). Under `Ieee754Total`, mixed NaN/non-NaN bounds, contradictory `nan_count`, and opposite-sign `[-NaN, +NaN]` bounds without a matching `nan_count` fail closed to `MayMatch`; only `nan_count == non_null_count` or same-sign `[±NaN, ±NaN]` bounds prove an all-NaN unit.
- **Malformed bounds and literals:** Inverted bounds, wrong-width fixed bounds or `FixedLenByteArray` literals (including on all-NaN `FLOAT16`), physical-type mismatches, empty decimal slices, and out-of-range `OffsetIndex::page_row_range` all fail closed to `MayMatch`.
