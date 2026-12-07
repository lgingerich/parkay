# parkay

A ground-up Rust implementation of a Parquet reader and writer aimed at maximum performance. Parkay is in early development.

- Design and big decisions: [`docs/design.md`](docs/design.md)
- Built subsystem rationales: [`docs/subsystems/`](docs/subsystems/)
- Module boundaries and invariants: [`ARCHITECTURE.md`](ARCHITECTURE.md)
- Contributor and agent workflow: [`AGENTS.md`](AGENTS.md)
- What has been measured: [`docs/perf/`](docs/perf/)

## Why

I'm building this for two reasons:

1. Parquet is the default storage format of the data world. Newer formats show real promise, but before the ecosystem moves on, I want to push a Parquet reader and writer as close to the hardware limits as they can go.
2. The engineer's job has already moved from writing code to building the environment agents write it in: the tests, measurements, and rules that keep their work correct and fast. This project is my attempt at doing that well, without a big lab's token budget.

### AI-driven development

**My job:** decide what parkay supports and what we trade off to support it, steer the architecture and API toward a design that's pleasant to use, and plan how it fits into the query engines and table formats that read Parquet. I also review where the agents are headed and pull them back when the code stops making sense.

**The agents' job:** write the code, and prove it's correct and fast with the tools below.

Parquet suits this kind of work because reading and writing it are stateless: bytes go in and values come out, or the reverse. Every change can be checked automatically, with no services, timing, or setup involved. The main pieces:

- **Measure, then verify**: project tasks are `cargo xtask` commands, written in Rust and run through cargo instead of shell scripts. Each prints a short summary and writes the full log to a file so agents spend few tokens reading results. An optimization goes through a loop:
  1. `profile` finds where the time goes.
  2. `asm` shows what the compiler made of a change.
  3. `bench --against` runs an A/B comparison on the same machine, and `report` calls it faster or slower only when it passes a statistical test.
  4. `fuzz` runs every target in parallel against arrow-rs to confirm the behavior didn't change.

  The measuring lets agents make aggressive changes, and the fuzzing makes those changes safe to keep.
- **[`AGENTS.md`](AGENTS.md)**: working rules written from reviewing past agent sessions, so each mistake is made once.
- **[`docs/perf/`](docs/perf/)**: what was tried, measured, kept, and rejected, so later sessions don't repeat dead ends.


## Misc Ideas

- O(1) random access:
  - Parquet has two compression layers: type-agnostic codecs (ZSTD, LZ4, etc.), as well as type-aware encodings (PLAIN, RLE, ALP, etc.)
  - Using a general compression codec improves compression ratio's, but in turn, obfuscates individual row-level data
  - If we were to disable general compression in Parquet settings, I think it should be possible to give O(1) random access, at least for certain encodings
  - Need to investigate more if we would have the necessary stats to point to exact byte-level offsets for individual row access. We probably don't, but maybe there's something I can build which is still compliant with the Parquet spec.
  - **MOTIVATION**: O(1) random access is a significant benefit of alternative file formats like Vortex and Lance. If Parquet could offer something similar, in many cases, it would be worth losing a bit of compression in return for significantly faster data reads (decoding) and lower memory overhead. This would likely need to be paired with predicate filtering pushed down into encoded data pages (i.e. filter data from WHERE clause before decoding).
  - Good blog to consider about using custom Parquet indexes: https://datafusion.apache.org/blog/2025/07/14/user-defined-parquet-indexes/
    - I can put a btree index in this custom index. Lance has Btree support. Also review zone maps.
    - Then in this parkay reader, I just need add a read/write API for customm indexes.

## Setup

```bash
git clone --recurse-submodules https://github.com/lgingerich/parkay
# or, in an existing clone:
git submodule update --init
```

Builds use [`kache`](https://github.com/kunobi-ninja/kache) as the `rustc-wrapper` (set in `.cargo/config.toml`). Install it with `cargo install kache --locked`, or build without it with `RUSTC_WRAPPER= cargo build`.

## License

Apache-2.0. See [LICENSE](./LICENSE). `format/parquet.thrift` and the `testdata/parquet-testing` submodule are also Apache-2.0, from the Apache Parquet project.
