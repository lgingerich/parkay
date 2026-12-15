# Adaptive scan layer (proposal)

> **Status: very experimental proposal. It may never be built.** This is an exploration of an idea, not a plan and not part of the roadmap in `docs/design.md`. Nothing here is built and nothing here is decided, and the whole approach may be dropped once it is measured or once the simple scanner proves good enough. Do not build towards it, and do not treat anything below as a requirement on other code.
>
> It describes the layer `docs/design.md` calls the reference scanner, plus the planning a host engine could drive instead of that scanner. The questions that need a decision are collected in [Open questions](#open-questions). Every threshold is a named parameter whose value comes from measurement, and every performance expectation is a hypothesis until it is in `docs/perf/`.

## The idea in brief

If we knew everything about a scan ahead of time (where every surviving row lives, what every page costs, how fast the storage and the consumer are), we could write down the plan that finishes soonest. We never know all of that up front. This proposal closes the gap with as little machinery as possible, by following three rules in order:

1. **Use exact information before predictions.** Much of what a plan needs is stated in the footer, or becomes known inside the row group being read before the expensive work starts. A decision made from exact information cannot be wrong, and needs no model.
2. **Where a prediction is unavoidable, try the alternatives and keep the faster.** There are only a few such decisions and each has two or three options. Measuring the real objective directly needs no cost model and makes no assumptions about the data.
3. **Bound what a wrong choice can cost.** Every choice is made for one row group and can be reversed at the next.

There is deliberately **no cost model** in this proposal. A model that estimates every cost in seconds is the obvious alternative, and it is listed under [Deferred](#deferred) with the measurement that would justify it.

## Scope

In scope: one **scan request** against one or more Parquet files. A scan request states:

- the files;
- the projected columns;
- a conjunction of single-column predicates from the core's closed set (compare, range, set, null);
- optionally a row limit, and whether row order must be preserved;
- a memory budget and a worker count.

Out of scope, as in `docs/design.md`: joins, general expressions, and anything else that belongs to a query engine. Multi-column expressions stay in the caller. The core keeps its rule: no I/O, no threads, no hidden state.

Local files come first. Remote storage changes the I/O decisions and is sketched separately under [Remote storage](#remote-storage-later).

## What throughput is bounded by

A scan is always held back by one of four things. The scheduler's job is to keep that one busy with useful work.

| Bound | What sets it | What the scheduler can do about it |
|---|---|---|
| Storage | Bandwidth, latency per request, how both change with concurrency | Read fewer bytes; group requests well |
| Decode CPU | Codec and decoding speed per core, times cores | Skip work; balance work across cores |
| Memory bandwidth | How fast the machine moves bytes, shared by all cores | Write each value once |
| Consumer | How fast the caller takes batches | Apply backpressure; do not decode ahead without bound |

## What "ideal" means, and how a scan is judged

The goal is **time**. The ideal plan is the one that delivers the result soonest, not the one that reads the fewest bytes or uses the least CPU. Those usually agree but not always: reading a small gap between two ranges is faster than making a second request, and decoding a few unneeded rows can be faster than waiting to learn that they were unneeded. Bytes read and CPU spent are therefore diagnostics that explain a slow scan. Neither is a target.

A scan is judged against two yardsticks.

**The best fixed plan (reachable).** The adaptive choices below pick among a small set of fixed settings. The benchmark harness runs every fixed setting on a fixture and takes the fastest. The scan layer should finish within a small margin of that plan without being told which one it is, on every fixture. This yardstick is honest because it is a plan that actually ran.

**The floor (not always reachable).** No plan beats

```text
time_floor = max( cpu_needed / workers,  bytes_needed / storage_bandwidth,  longest_chain )
```

where `cpu_needed` and `bytes_needed` are taken from the best fixed plan, and `longest_chain` is the longest sequence of work that cannot be parallelized (for example: a row group's predicates, then its largest column). Finding the best schedule for tasks with dependencies is a hard problem in general and this floor often cannot be met exactly. It is a sanity check on how much could remain, in the way the copy floor is for the column reader.

When a scan misses the best fixed plan, three diagnostics say where to look:

| Diagnostic | Compared with the best fixed plan | Points at |
|---|---|---|
| Bytes fetched | More | Index or fetch decisions |
| Core-seconds spent | More | Pruning, predicate order |
| Idle worker time | More | How work was cut and ordered |

## What is known, and when

| Tier | Source | What it tells us | Price |
|---|---|---|---|
| Exact, free | Footer (`Metadata::extract` into `ChunkFacts`) | Row counts, chunk sizes and offsets, codecs, encodings, min/max, null counts, which indexes exist and how large they are | Already paid by `open` |
| Exact, cheap | Page index, Bloom filter, dictionary | Page boundaries, per-page min/max, set membership, the values present in a chunk | A small read and decode per chunk |
| Exact, in time | The row selection of the row group being read | Which rows survive, before any projected column is decoded | The predicates' own work |
| Measured | Counters from finished row groups | What each choice actually cost | Free, but about the past |

The third tier is the important one. Because predicates run before projected columns, the expensive part of a row group is always planned with the true selection in hand. The scan layer rarely has to guess selectivity. This holds on sorted data too, where selectivity changes sharply across a file and any prediction from earlier row groups would be wrong at exactly the row groups that matter.

## Architecture

```text
                     scan request
                          |
        +-----------------v------------------+
        |  Planner  (no I/O, no threads)     |   facts + measurements -> tasks
        +-----------------+------------------+<------------------+
                          | tasks                                | counters
        +-----------------v------------------+                   |
        |  Driver  (threads, I/O, memory)    |-------------------+
        |  reference scanner, or host engine |
        +-----------------+------------------+
                          | bytes, buffers
        +-----------------v------------------+
        |  Core  (metadata, pages, columns)  |
        +------------------------------------+
```

- **Planner.** Pure and single-threaded: a step function, like the core. Given the request, the footer facts, and the counters reported so far, it returns the next tasks. It never fetches or decodes.
- **Driver.** Owns threads, I/O, buffers, and the memory budget. It runs tasks with the core and reports counters. The reference scanner is one driver. A host engine is another: DataFusion's morsel interface has the same shape (CPU-only planning steps that hand back pending I/O), so the engine's own threads can run Parkay's tasks.
- **Core.** Decodes one column chunk into the caller's buffers, as today.

There is one planner interface, and the reference scanner uses the same one a host engine would.

## How a row group is read

Every row group goes through the same steps. This is the single read path.

1. **Exclude the row group** from footer statistics if no row can match. Free.
2. **Decide which predicates are already settled.** If the footer proves every row matches a predicate, that predicate is dropped for this row group. If it proves nothing either way, the predicate is **unsettled**.
3. **Consult indexes** for unsettled predicates, when the rule in [Decisions](#decisions) says to. This may exclude pages or the whole row group.
4. **Run the unsettled predicates in order.** Each reads its column only for rows still alive and narrows the **selection** (the core's bitmask of surviving rows). If the selection becomes empty, stop.
5. **Read the projected columns under the selection.** Pages with no surviving row are neither fetched nor decompressed. Inside a page, the core chooses per page between skipping to survivors and decoding densely then compacting, as `docs/design.md` already states.
6. **Deliver the batch.**

A scan with no predicates is steps 5 and 6 alone.

Predicates always run before projected columns. Decoding everything at once and filtering afterwards is not an option in this proposal. It can win in one case, a file with very few row groups and predicates that reject little, and that case is listed under [Deferred](#deferred).

## How work is cut

There are two levels, and the choice between them uses only footer facts.

| Level | A task is | Used when |
|---|---|---|
| Row group | One whole row group: one worker runs steps 1 to 6 | There are enough row groups, of similar enough size, to keep every worker busy |
| Column chunk | One column of one row group | Otherwise |

At the **row group** level there are no dependencies between tasks, nothing is shared between workers, and the plan is the one a simple scanner would make. Most scans of ordinary files stay here.

At the **column chunk** level, a row group's predicates run one after another (each depends on the selection so far), then its projected columns run in parallel, each on its own reader into its own buffers. This needs nothing new from the core and shares no buffer between threads.

The rule: cut by column chunk when the largest remaining row group is more than a set share (`task_share_max`) of the remaining work per worker. Work is measured by **uncompressed bytes from the footer**. That is a deliberate simplification: bytes ignore that codecs and encodings differ in speed. Its ceiling is a file where columns of similar size differ greatly in decode cost, and the upgrade path is to weight bytes by a measured rate per column.

Two further cases:

- **A row group too large for the memory budget** is read in row ranges, each column running through its ranges in order with one reader. Columns still run in parallel. This is how `ColumnReader` reads today.
- **Cutting inside a column chunk** (page runs) is deferred. It is the only cut that helps a file whose work is mostly one column chunk, but it brings shared output buffers and extra work for variable-width columns. See [Deferred](#deferred).

Cutting inside a page is never useful: a page is one compressed block, and is already about the smallest piece worth handing to another thread.

## Decisions

Each decision is listed with the kind of information it uses. Only two of them involve trying and measuring.

### From exact information (cannot be wrong)

| Decision | Rule |
|---|---|
| Skip a row group | Footer statistics prove no row matches |
| Drop a predicate for a row group | Footer statistics prove every row matches |
| Skip a page of a projected column | The selection has no survivor in it |
| Skip or compact within a page | Density and run count of the selection (inside the core) |
| Row group tasks or column chunk tasks | The byte rule above |
| Fetch the page index for a predicate | The predicate is unsettled, the index exists, and it is small next to the column chunk it could exclude (both sizes are in the footer) |
| Merge two reads | The gap is cheaper to read than a second request is to make |

All of these follow the core's rules for trusting statistics. When those rules say "do not prune", nothing is pruned.

### By trying and keeping

**Predicate order.** The objective is the time spent on predicates per row entering the row group, which the driver measures directly.

- Start in an order chosen from the footer: predicates on smaller, cheaper columns first.
- Every so often (`trial_interval_row_groups`), read one row group with two neighbouring predicates swapped.
- Keep the swap if it was faster by a margin (`trial_margin`); otherwise go back.

This measures the thing being optimized, so it makes no assumption that predicates are independent of each other. The textbook rule (order by rows rejected per unit of cost) assumes independence, and real predicates are often correlated. Trials continue for the whole scan, so the order follows data that changes character partway through. A wrong trial costs one row group's worth of the difference.

**Whether an index keeps earning its fetch.** This applies where the exact rule cannot tell: an equality or set predicate whose value lies inside the min/max of nearly every row group, so the footer never settles it. The page index or Bloom filter is fetched for the first such row groups. If it excludes less than it costs to fetch and decode, fetching stops, and is tried again every so often. The cost of being wrong is a small read per row group in one direction and one row group read in full in the other.

### What short scans do

Trying and keeping needs row groups to learn from. A scan of a few row groups never gets past its starting choices, so those defaults matter and are set from the measurements in [Order of work](#order-of-work). Within one scan request, what was learned on one file carries to the next file with the same schema.

## The driver

The reference scanner's scheduler is deliberately plain.

- **One queue of runnable tasks.** A task is runnable when what it depends on is finished and its bytes are present.
- **One ordering rule.** Take the task of the earliest batch; within a batch, take the largest task first, because a batch is finished only when its largest column is. This is a rule of thumb, not an optimum. Greedy scheduling of this kind is known to stay within a constant factor of the best possible, which is why nothing cleverer is proposed.
- **One memory budget,** charged for fetched bytes, output being filled, and batches delivered but not yet taken. A new batch starts only when the budget allows, except that the earliest incomplete batch may always proceed, so the scan cannot stall on its own limit.
- **Interleaved hand-out.** Row groups are handed to workers in interleaved order across a file, not as contiguous blocks, so a region where everything is pruned does not leave one worker idle.
- **Per-worker state.** Each worker owns its `Codecs`, its readers' scratch, and its counters. Nothing on the decode path is shared or locked.
- **No false sharing.** Workers that write to the same cache line slow each other down even when they never touch the same value. Any per-worker value that is written often and stored next to other workers' values (counters in a `Vec` or array indexed by worker, the queue's atomic cursor, completion counts) sits alone on a 128-byte-aligned line. 128 rather than 64, because Apple M-series lines are 128 bytes and x86's adjacent-line prefetcher pairs 64-byte lines. Counters are written by their own worker and merged only when the planner asks for them. Buffers each worker allocates for itself need no padding: allocators serve each thread from its own pool. Padding is a rule to follow from the start, not a measured optimization. Anything beyond it waits for a profile that shows a contended line.
- **Reads.** On local files a worker reads the bytes it is about to decode. There is no separate I/O stage.
- **Order and limits.** If order is required, batches are delivered in row order. A row limit stops new tasks once it is met.
- **Failure.** An error in any task stops the scan. The error reported is the one earliest in row order, so the same input gives the same error regardless of timing.

Every queue and count is bounded: the planner plans a bounded number of row groups ahead (`plan_horizon_row_groups`), and memory is bounded by the budget.

## Safety

- **Untrusted indexes.** Page locations are checked against the chunk's byte range and against each other before use. A page that decodes a different number of rows than its location stated is an error.
- **Pruning soundness.** Data is excluded only through the core's statistics rules in `docs/design.md`.
- **Limits.** The memory budget and the core's `Limits` are enforced before allocation. Input, I/O, and limit failures return `Err`.
- **No `unsafe`.** Nothing in this proposal shares a buffer between threads.

## What the core must provide

Each of these is already planned in `docs/design.md`; this proposal adds no new requirement beyond the counters.

| Need | Today | Planned in |
|---|---|---|
| Dictionary-encoded columns | Built: materialized values or narrow dictionary codes | Step 2 (done) |
| Predicates that write a selection | Built: `ColumnReader::filter` and `filter_indexed` with encoded pushdown | Step 5b (done) |
| Reading a column under a selection | Built: `ColumnReader::read_selected` and `read_selected_indexed` | Step 5b (done) |
| Page index and Bloom filter decoding | Built: `OffsetIndex`, `ColumnIndex`, `BloomFilter` in `pruning/` | Step 5a (done) |
| Passing over pages that were never fetched | Built: `*_indexed` readers skip excluded pages using `OffsetIndex` | Step 5a (done) |
| Counters for the planner | `Progress` reports rows and bytes | Add rows in and rows surviving per predicate; the driver adds times |

## Remote storage (later)

On object storage a request costs a noticeable wait, so three things change. None is designed in detail here; they are scanner additions at Step 12.

- **Merging reads** uses the same rule with measured numbers: the break-even gap is latency × bandwidth of the storage in use.
- **Read-ahead:** bytes for coming row groups are requested early, as far as the memory budget allows.
- **Fetching projected columns before the predicates finish.** Waiting for the selection costs a second round of requests. When recent row groups kept most pages, the projected columns are fetched together with the predicate columns. This is the one place the design predicts selectivity, and a wrong prediction costs wasted bytes, never a wrong result.

## Measuring it

1. **A layout corpus** in which plans differ. Each fixture isolates one thing:
   - many even row groups (the control: the adaptive parts must cost nothing here);
   - a single large row group, and a few row groups of very different size;
   - survivors clustered in one region, and the same number scattered evenly;
   - sorted data, where selectivity changes sharply across the file;
   - two correlated predicates, where the textbook order is wrong;
   - a predicate that statistics cannot settle but a dictionary or Bloom filter can;
   - one wide string column among narrow integer columns.
2. **A sweep** that runs every fixed setting on each fixture, giving the best fixed plan.
3. **A report** per fixture: time against the best fixed plan and against the floor, the three diagnostics, and the same scan by DataFusion with arrow-rs and by DuckDB as references.

## Order of work

Each stage ends with a report, and a later stage is built only if the report shows the gap it closes. This fits inside Steps 5, 7b, 10, and 12 of `docs/design.md`.

| Stage | Adds | Built |
|---|---|---|
| 0 | Layout corpus, sweep, report, measured on existing engines | First; it decides how much of the rest is needed |
| 1 | Planner interface and plain driver: row group tasks, one queue, projection, footer pruning, positioned reads | Always; this is the Step 7b scanner |
| 2 | Predicates before projected columns, page index rule, both try-and-keep decisions | With Step 5 |
| 3 | Column chunk tasks | If the few-row-group fixtures show idle workers |
| 4 | Host-engine driver over the same planner (DataFusion) | With Step 10 |
| 5 | Remote storage | With Step 12 |

## Decided against in this proposal

| Idea | Why not |
|---|---|
| Cutting work inside a page | A page is one compressed block, and is already near the smallest piece worth handing over |
| Separate queues and budgets per stage | One queue, one ordering rule, and one budget cover the same cases with less to get wrong |
| Planning the whole scan up front | A bounded horizon costs less and uses fresher facts |
| Running the same work twice speculatively | Spends the binding resource on purpose |
| Threads or a planner inside the core | The core stays a set of steps; the planner sits above it |

## Deferred

Each of these is more machinery than the proposal above. Each is built only when the stated measurement shows the simple design losing.

| Idea | What it would add | Build it if |
|---|---|---|
| A cost model (every cost estimated in seconds, corrected from measurements) | Decisions computed from estimates instead of tried | Try-and-keep is measurably slow to settle, or the number of choices grows beyond a few |
| Page-run tasks writing into shared output buffers | Parallelism inside one column chunk | A realistic file has most of its work in one column chunk. Needs page locations, a reader that starts at a given page, edge handling for bitmaps, an answer for variable-width columns, and a safe way to hand slices of one buffer to pool threads. Splits fall on multiples of 1024 rows: a split inside a validity-bitmap byte would make two threads write one byte, which is a data race, and 1024 rows (128 bytes of bitmap) also keeps the threads off each other's bitmap cache lines. A value buffer whose start is not 128-byte aligned can still share one line at each split point, but at roughly 1M values per task that costs nothing measurable |
| Decoding everything at once, filtering afterwards | No waiting on predicates | Files with very few row groups and predicates that reject little show idle workers after Stage 3 |
| Evaluating a row group's predicates in parallel and combining the results | A shorter chain of dependent work | The same condition as above |
| Byte counts weighted by measured decode rate | Better balance when columns differ in cost | Column chunk tasks are visibly unbalanced |
| Parking workers when more stop helping | Less contention at the memory-bandwidth limit | Throughput is flat or falls past some worker count |
| Hints from the caller (known selectivities, cached metadata) | Better starting choices | Short scans are a measured problem |

## Prior work

The first three were checked when this was written. The rest are cited from memory and need their details confirmed before being relied on.

| Source | What it bears on |
|---|---|
| Li, Lu, Chandramouli, "Selection Pushdown in Column Stores using Bit Manipulation Instructions", SIGMOD 2023 | Selecting values from Parquet's encoded data; Step 5b of `docs/design.md` |
| Durner, Leis, Neumann, "Exploiting Cloud Object Storage for High-Performance Analytics", VLDB 2023 | Request sizing and concurrency on object storage |
| Zimmerer et al., "Pruning in Snowflake: Working Smarter, Not Harder", SIGMOD 2025 | How selective real queries are; pruning for limits |
| Leis et al., "Morsel-Driven Parallelism", SIGMOD 2014 | Handing out small units of work at run time |
| Abadi et al., "Materialization Strategies in a Column-Oriented DBMS", ICDE 2007 | Predicates before projected columns, and when that loses |
| Hellerstein and Stonebraker, "Predicate Migration", SIGMOD 1993; Babu et al., "Adaptive Ordering of Pipelined Stream Filters", SIGMOD 2004 | The textbook predicate order, and why correlation breaks it |
| Răducanu, Boncz, Zukowski, "Micro Adaptivity in Vectorwise", SIGMOD 2013 | Trying alternatives and keeping the faster, without a model |
| Graham, "Bounds on Multiprocessing Timing Anomalies", 1969 | The floor, and how close greedy scheduling gets to it |

Rules taken from other engines' source: one queue ordered by position, interleaved hand-out, and "the earliest batch may always proceed" from ClickHouse; trial swaps of predicate order from DuckDB.

## Open questions

1. **Where the planner lives.** A module of this crate above `column` and `metadata`, or a separate crate with the reference scanner. This restructures modules, so it needs sign-off. *(Stage 1.)*
2. **Order by default.** Delivering batches as they complete gives better throughput; preserving order is what most callers expect. DuckDB always preserves it and ClickHouse does not by default. *(Stage 1.)*
3. **Local reads.** Positioned reads only, as `docs/design.md` names, or also memory mapping. *(Stage 1.)*
