# mc8 REPORT — Engram prefill: are future-chunk row IDs knowable early, and what still blocks first token

Assignment C8, coordinator C lane. Private development research only.
Inputs: V = `reference-v8/kernels`, H = `reference-v8/control-plane`, `compare-v1/mc1`.
Nothing committed, nothing deployed, no engine or control-plane source edited, no network,
[Local workflow details omitted.]
One core (7), one job, lock 7. Dev machine only.

---

## 1. Decision

**Yes — Engram row IDs for an uncached future chunk are fully knowable before the previous
layer and before the previous chunk, for both Engram layers and every chunk. The IDs are a
pure function of the token window, computed on the host, with no dependence on any layer
activation. Nothing in the model can invalidate them.**

**But knowing the IDs early is not the binding constraint.** The first-token Engram exposure
breaks into two parts with opposite characters:

- At **8192-row steps** the exposure is dominated by **host CPU ordering**: the gather sorts
  and groups the *entire* step before submitting its first read. Measured 7.66 ms before the
  first read is even issued, versus 3.20 ms of modelled device time for the first chunk. This
  part is removable losslessly, and the fix is an ordering change.
- At **512-row steps** the exposure is dominated by the **device**: a fixed 2048-block read set
  for chunk 0 costs 3.20 ms against 0.29 ms of host prep. This part is *not* an ordering
  problem and no reordering I tested helped it.

**Handed to coordinator C: stream the gather per chunk instead of preparing the whole step
before the first submission** (§10). It is order-identical to the current code, needs no new
memory class, does 28% *less* total host work, and removes 7.52 ms of the 10.86 ms first-chunk
exposure at 8192-row steps. It is the only candidate of the five I tested that removes work
from the first-token path.

No speed claim is made anywhere in this report. Every number is either an exact integer count
or a break-even statement with its assumptions named.

---

## 2. Deliverable 1 — the derivation, and which stages still block first token

### 2.1 Row IDs are a pure function of the token window

`engram_hash_row` (`math.cpp:170-189`) takes `(layer_idx, tokens[4], pad_id)` and nothing else:

- it applies the blocked/pad rule to the 4-token window,
- folds `rolling = tok[0]*kMult[layer][0]` then `rolling ^= tok[i]*kMult[layer][i]` for i=1..3,
- and emits `rows_out[col] = offsets[col] + rolling % primes[col]` for the 24 columns.

There is no activation input, no hidden state, no position counter beyond the 3-token history,
and no floating point. The transport twin (`engram_io.cpp:1033-1084`) is the same arithmetic
with the same constants (`engram_io.cpp:358-383` primes/offsets; `math.cpp:14-17` multipliers,
identical to `engram_io.cpp:378-381`). The local-row mapping (`forward.cpp:2937-2939`) is a
pure offset add. Owner rotation (`engram_io.cpp:388,1086-1093`) is a pure function of the column
index.

**Consequence.** The complete 409,600-token read set for both Engram layers is computable at
tokenization time. Row IDs for chunk *k+1* are knowable before chunk *k* runs, and before any
layer runs, for every chunk and both layers. The prefetch worker needs no model output.

### 2.2 Stages still on the first-token path

Read from source, in order, with what this study measured or modelled:

| # | Stage | Source | Cost at 8192 rows | Cost at 512 rows | Removable by reordering? |
|---|-------|--------|-------------------|------------------|--------------------------|
| 1 | Control-plane chunking, slot order | `ffi.rs:84,96,2072,2089,4171` | not measured | not measured | no — sets the chunk shape |
| 2 | Stage row metadata (5 async H2D) | `forward.cpp:2904-2918` | not measured | not measured | no |
| 3 | Host n-gram hash, both layers, all rows | `forward.cpp:2920-2946` | **0.80 ms** measured | **0.05 ms** measured | **yes** — hash chunk 0 only; defer layer 1 |
| 4 | Wake the prefetch worker | `forward.cpp:2948` | ~0 | ~0 | no |
| 5 | Gather prep: build + sort + group + block-sort, **whole step** | `engram_io.cpp:1675-1774` | **7.26 ms** measured | **0.27 ms** measured | **yes** — the finding in §5 |
| 6 | Device: chunk 0 is 2048 blocks | `engram_io.cpp:1786-1900` | 3.20 ms modelled | 3.20 ms modelled | **no** — device-bound |
| 7 | Scatter, pad checks, publish chunk 0 | `engram_io.cpp:1851-1888,1782-1803` | not measured | not measured | no |
| 8 | `apply_engram` wait per chunk | `forward.cpp:407,457` | structural | structural | no — it is the consumer |

**First read of Engram layer 0 is submitted 7.66 ms into an 8192-row step and 0.29 ms into a
512-row step** (measured, dev CPU). Everything in rows 3 and 5 is serial host CPU that runs
before the GPU has done anything, and before any read is issued.

### 2.3 Stages that do *not* block first token but are worth knowing

- **Tier-1 publishes only after the whole gather returns** (`engram_io.cpp:2020-2029`), so hot-row
  cache hits from the current step are not visible to the current step. One-step population lag.
- **Graph-capture mode waits for the whole step** (`cp_graph.cpp:133`), not per chunk. Under graph
  capture the per-chunk publish path is bypassed entirely.
- **The control-plane → engine Engram prefetch hint channel is declared and dead.**
  `prefetch_rows[48]` exists in `halomesh_engine.h:19,66,77,88` (flags bit0 "prefetch_rows valid",
  comment "layer 0..1 x 24 columns for first next token") and is mirrored and zeroed in
  `ffi.rs:60,200,221,260` — but **no code in V reads it**. The channel that would carry exactly
  the early row IDs this study proves are computable is already declared and never wired.
- **Tier-0 and Tier-1 are off by default.** `engram_hot_bytes` defaults to 0 (`main.rs:265`),
  `hot_cache_bytes: 0` (`main.rs:322`), and `engram_policy` returns an empty policy when the
  budget is at or below `kEngramReserve` (256 MiB). Tier-0 additionally requires a whole
  contiguous Layer-1 family (~48M rows, ~13 GB) so it never activates at realistic budgets,
  even though the interface (`hm_engram_tier0_create` with arbitrary `local_row_start`/`row_count`)
  would accept a partial pin. The policy, not the interface, is the limit.

---

## 3. Deliverable 2 — the replay and its counts

`engram_replay.cpp` is an independent bounded CPU replay of the legal lookup order. It
transcribes the source constants and hash arithmetic bit-exactly (no floating point in the ID
path), reimplements the S3-FIFO Tier-1 policy, and reimplements the progressive gather block
grouping and `(earliest_chunk, block)` ordering. It reads nothing from any drive, target or
model payload. **It is a counter, not a simulator of speed.**

### 3.1 Layout (rank 1 simulated; all three ranks computed)

| Engram layer | Local rows | Blocks | File bytes |
|---|---|---|---|
| 0 | 128,002,200 | 8,533,480 | 34,953,134,080 |
| 1 | 128,005,700 | 8,533,714 | 34,954,092,544 |

Rank row totals per layer: rank 0 = 128,001,934 / 128,005,438; rank 1 = 128,002,200 /
128,005,700; rank 2 = 128,002,034 / 128,005,544. Rank 1 owns columns 2,5,9,12,15,16,19,22.

Host hash cost: **88.2 ns/row** (dev CPU, **not** the target; 48 modulos per row).
`measured_requests_per_block = 1.0038` on the cold baseline.

### 3.2 Solo cold prefill, 8192 rows/step, 409,600 tokens, 50 steps

| Quantity | Engram layer 0 | Engram layer 1 |
|---|---|---|
| Row requests | 3,276,800 | 3,276,800 |
| Distinct rows | 3,275,929 | 3,275,990 |
| Duplicate row requests | 871 (0.027%) | 810 |
| Blocks submitted | 3,264,307 | 3,264,164 |
| Compulsory distinct blocks | 2,720,821 | 2,720,518 |
| **Duplicate block reads** | **543,486 (16.6%)** | 543,646 |
| Bytes read | 13.37 GB | 13.37 GB |
| Peak in-flight bytes | 262,144 | 262,144 |
| compulsory / submitted | 0.833506 | 0.833450 |
| Per-step first chunk ready | 3,200,000 ns | 105,260,000 ns |
| Per-step device busy | 102,060,000 ns | 102,064,000 ns |

### 3.3 Mixed prefill under decode load, 8 sessions, 504 prefill + 8 decode rows/step, 6,504 steps

| Quantity | Engram layer 0 | Engram layer 1 |
|---|---|---|
| Row requests | 26,630,656 | 26,630,656 |
| Duplicate row requests | 453 | 419 |
| Blocks submitted | 26,624,324 | 26,624,258 |
| Compulsory distinct blocks | 8,156,756 | 8,156,516 |
| **Duplicate block reads** | **18,467,568 (69.4%)** | 18,467,742 |
| Bytes read | 109.05 GB | 109.05 GB |
| compulsory / submitted | 0.306365 | 0.306357 |
| Per-step first chunk ready | 3,200,000 ns | 9,597,663 ns |
| Per-step device busy | 6,397,663 ns | 6,397,663 ns |
| Total first-chunk stall | 20,812,800,000 ns | 20,812,800,000 ns |

**At 512-row steps, 50% of the per-step device time is pipeline bubble** — first chunk ready at
3,200,000 ns against 6,397,663 ns of device busy. The consumer waits for the first chunk while
the device is still working on chunks it does not need yet.

### 3.4 Negative control — all-unique

`solo8192-allunique-control`: `dup_row_requests = 0`, `dup_block_reads = 0`,
`compulsory_over_submitted = 1.000000`. **The counting machinery is validated**: with distinctness
forced across the whole run, compulsory reads equal submitted reads exactly, so the 16.6% and
69.4% duplication figures are properties of the workload, not artefacts of the counters.

`mixed512-allunique-control`: compulsory distinct blocks = 8,533,480 = exactly the block space.
The block space saturates, which is the expected limit.

### 3.5 Second control — repetitive

`solo8192-repetitive-control`: 25,617 distinct rows of 3,276,800 requests (99.2% duplicate),
25,617 blocks, 529 compulsory, **104.9 MB read instead of 13.37 GB — 127x less I/O**. This is
the shape a shared-prefix or warm workload would take, and it is the case the hot-row cache is
built for.

### 3.6 Hot cache, prefetch and asynchronous paths as they actually are

| Path | What the source does | What the replay measured |
|---|---|---|
| Tier-1 hot-row cache | S3-FIFO, `engram_io.cpp:394-491,617-760,1196-1378`; off by default | `mixed512-tier1-1M`: **28,205 served of 26,630,656 = 0.106%**. Useless for cold independent histories. |
| Tier-0 pin | whole contiguous Layer-1 family, `engram_io.cpp:1384-1557`; policy `engine.cpp:997-1021`; setup `engine.cpp:1092-1137` | Never activates at realistic budgets (~48M rows, ~13 GB). |
| Async prefetch worker | one thread, layers **sequentially**, `forward.cpp:221-348`, `runtime_internal.hpp:1076-1199` | Layer 0 completes before layer 1 starts. Correct order (layer 0 is needed at model layer 1, layer 1 at model layer 14). |
| Queue | io_uring READ_FIXED, staging 64 slots, QD 64 default (env `HALOMESH_ENGRAM_QD`, 16..128) | Peak in-flight 262,144 B = QD x 4 KiB, as expected. |
| Engram prefetch hint | declared, **no reader** | dead channel (§2.3). |

### 3.7 Stale request / cancel

`cancel_after_submissions = 1500`, `submitted = 1500`, `scattered_before_cancel = 1472`,
`discarded_after_cancel = 28`, `published_chunks_before_cancel = 0/2`,
`inflight_reads_at_cancel = 28`, `inflight_bytes_at_cancel = 114,688`,
`drain_ns = 100000` (one device round trip), `alias_events_during_drain = 0`,
`rows_left_in_landing_buffer_after_cancel = 1472`.

The source drains every outstanding read before it breaks (`engram_io.cpp:1903-1911`), and slots
are not reused until the drain completes, so **cancel is alias-safe**. The cost is one round trip
plus 1472 rows left in the landing buffer, scrubbed only by `EngramPrefetch::scrub`.

### 3.8 Alias failure — the timeout-then-reuse case

Scenario: QD 64, 5 of 64 reads take 50x latency, deadline reached with them in flight.

- **Policy A (what the source does):** `alias_events = 0`, but the reader is poisoned via
  `failed = true` (`engram_io.cpp:1724-1726`) and every later gather returns `HM_TRANSPORT_E_FATAL`.
  `engram_available_for_rest_of_process = 0`. Safe, and it fails loudly.
- **Policy B (hypothetical keep-alive):** `stale_completions = 5`, `misattributed_to_new_blocks = 5`,
  `row_requests_fed_wrong_page = 5`.

**Policy B is silent.** The flat sink records no row identity (`ProgressiveRowSink::set_row` is a
no-op when `rows == nullptr`, `engram_io.cpp:1627-1629`), and the only guards are the 16-byte
trailing pad and the 8-byte slot pad (`engram_io.cpp:1856-1876`) — a wrong but well-formed Engram
page passes both. The slot alias guard (`engram_io.cpp:1818,1834-1840`) is what prevents this, and
it works only because the drain completes before slots are reused.

---

## 4. Negative results

Four candidate order changes were implemented and tested. **Three do nothing or are worse.**

1. **Lead window (prefetch step k+1 rows during step k).** `solo8192-lead8192`: 5,929 lead hits,
   first-chunk ready 3,200,000 → 3,298,000 ns — *worse*. `mixed512-lead504`: 478,325 lead
   submissions, 103,461 hits, submitted 26,624,324 → 26,546,382 — only **0.3% fewer reads**.
   **Diagnosis: the lead is queue-starved, not window-starved.** A 512-row step needs ~4094
   blocks and the whole step takes 6.4 ms of device time at QD 64, so the queue is full of the
   *current* step work. The lead got ~73.5 submissions per step out of ~4094 slots (~1.8%).
   In the consumer-model sweep the lead does help when the GPU is slow enough to leave queue
   slots free (L0 stall −11.6% at layer_ns = 1M, −13.2% at 4M) and does nothing once the GPU is
   fast. That is the signature of queue contention, not of an ordering win.
2. **Merged Engram layers (submit both layers together).** Identical to baseline at every sweep
   point: L0/L1 first-chunk and stall match to 7 digits. The constraint is queue throughput, not
   the submission order between layers. Device busy doubles (12,795,326 ns) for no gain.
3. **Decode-row urgency (hoist decode rows ahead of earlier chunks).** Strictly worse: L0 first
   chunk 3,200,000 → 3,300,000 ns, and first-chunk stall 20,812,800,000 → 21,463,200,000 ns.
   **Why:** `ffi.rs:4171` puts the prefill slot at index 0 and decode slots at 1+, so decode rows
   land in the *last* chunk. Hoisting them ahead of chunk 0 delays the chunk the consumer needs
   first. The control plane slot order and the Engram chunk order are coupled, and the current
   coupling is already the right one.
4. **Tier-1 hot cache at 1M rows.** 0.106% served. Cold independent histories have no hot rows.

---

## 5. The measured finding: whole-step preparation before first submission

This was not in the plan; it is the one stage the plan listed as blocking but did not price, and
pricing it changed the recommendation. `prep_cost.cpp` measures it directly.

### 5.1 What the source does

`gather_8col_progressive_impl` builds **all** `token_count x 8` requests, sorts **all** of them by
`(row, index)`, groups **all** blocks, and sorts **all** blocks by `(earliest_chunk, block)` —
and only then submits the first read (`engram_io.cpp:1675-1774`, first submit at `1786`).
For an 8192-row step that is 65,536 requests and 65,296 blocks prepared before chunk 0 is served.

### 5.2 The measurement (dev CPU, not the target; 200 reps)

| Step | Layer | Source first-submittable | Incremental first-submittable | Ratio | Total work, source/incremental |
|---|---|---|---|---|---|
| 8192 | 0 | **7,661,260 ns** | **144,320 ns** | **53.1x** | 1.382 |
| 8192 | 1 | 7,421,543 ns | 142,785 ns | 52.0x | 1.412 |
| 512 | 0 | 290,427 ns | 128,695 ns | 2.26x | 1.141 |
| 512 | 1 | 300,345 ns | 127,803 ns | 2.35x | 1.175 |

Per-phase at 8192 rows, layer 0 (ns/step): source `hash 401,823 / build 105,745 / sort_req
2,750,972 / group 974,788 / sort_blk 3,427,762`; incremental `hash 403,121 / build 28,684 /
sort_req 1,891,020 / group 2,955,117 / sort_blk 260,041`.

**The incremental variant does 28-29% *less* total host work**, because summing per-chunk sorts
(`32 x 2048 log 2048`) is cheaper than one global sort (`65536 log 65536`). The cross-chunk
block dedupe map is the dominant new cost (~2.0 ms of the 5.54 ms total at 8192 rows).

### 5.3 It is lossless, and provably order-identical

A block's `earliest_chunk` is the chunk in which it is first seen. Chunks are processed in order,
and the source sorts by `(earliest_chunk, block)`. Therefore per-chunk sorting concatenates to
**exactly** the source's global order. `prep_cost.cpp` asserts full ordered-list equality between
the two variants on every one of the 200 reps — not just equal block *sets*, equal block
*sequences*. The program aborts on mismatch; it did not.

### 5.4 Why chunk 0 needs no partition pass

The source computes `chunk = idx / (8 * 256)` from the request index alone (`engram_io.cpp:1700`).
Chunk 0 is therefore the contiguous prefix `idx < 2048`. An incremental gather needs no counting
sort or partition — it can prepare and submit chunk 0 after only the first 2048 requests exist.

---

## 6. Break-even conditions

Every number here is **L2**: it uses the device and consumer model. The assumptions are named
so measured values can be substituted.

Assumptions: chunk 0 = 256 rows x 8 rank-local columns = **2048 blocks**; device per-read latency
`L = 100 us` at `QD = 64`; archived solo cold-prefill rate **1,443 tok/s** (409,647 tokens /
283.8 s, parent brief); 40 model layers, Engram at model layers 1 and 14.

### 6.1 First-chunk exposure per step

| Step | Prep (measured) | Device chunk 0 (modelled) | Total exposure | GPU before model layer 1 | Hidden by |
|---|---|---|---|---|---|
| 8192, source | 7.661 ms | 3.200 ms | **10.861 ms** | 141.9 ms | 13.1x |
| 8192, incremental | 0.144 ms | 3.200 ms | **3.344 ms** | 141.9 ms | 42.4x |
| 512, source | 0.290 ms | 3.200 ms | **3.490 ms** | 8.87 ms | 2.54x |
| 512, incremental | 0.129 ms | 3.200 ms | **3.329 ms** | 8.87 ms | 2.66x |

### 6.2 Where the exposure appears, in tok/s

Exposure appears when GPU work before model layer 1 drops below the total exposure. Holding the
step shape fixed, that is a **throughput** threshold — a faster engine exposes Engram sooner:

| Step | Source | Incremental | Headroom gained |
|---|---|---|---|
| 8192 | exposed above **~18,900 tok/s** | exposed above **~61,200 tok/s** | **3.2x** |
| 512 | exposed above ~3,670 tok/s | exposed above ~3,850 tok/s | 1.05x |

**This is the practical value of the fix.** The 512-row mixed case is already within 2.5x of
exposure at the archived rate and the fix barely moves it, because there the fixed 2048-block
chunk-0 read set dominates. The 8192-row solo case has 13x margin today, but the fix takes it to
42x — which is what determines how fast the engine is allowed to get before Engram reappears.

### 6.3 Device break-even latency

At 512 rows the first chunk is free iff `2048/QD x L <= GPU_before_layer_1 - prep`:

- source: `L <= 268 us` at QD 64 (~239k IOPS)
- incremental: `L <= 273 us` at QD 64 (~234k IOPS)

At 8192 rows the equivalent bound is `L <= 4.19 ms` (source) or `4.43 ms` (incremental) —
far outside any plausible NVMe figure. **The 512-row mixed case is the only one where a device
measurement can change the answer, and it needs a 4 KiB random read at QD 64 on the dedicated
Engram NVMe.** That measurement is not authorized here.

### 6.4 The 69.4% duplication is real but not the lever

In mixed mode 18,467,568 of 26,624,324 block reads (69.4%) are re-reads of a block read earlier
in the run. This is intrinsic, not a bug:

- rows are distinct (453 duplicate row requests in 26.6M), so a **row** cache misses;
- blocks repeat at random over a 33.4 GB working set (8,156,756 compulsory blocks), so an
  affordable **block** cache hits only about `C/B` of the time. At 4 GiB that is ~12%.

And it is irrelevant to wall time while the reads stay hidden. It becomes the lever only in the
regime where the device is exposed, i.e. the 512-row case in §6.3.

---

## 7. Overhead

**Of the proposed change** (measured on the dev CPU, per 8192-row step):
- Total host work **falls 28-29%** (7.66 ms → 5.54 ms). It is not a trade, it is a saving.
- New cost: a cross-chunk block dedupe map, ~2.0 ms of the 5.54 ms. Bounded by the step's block
  count (~65,296 entries, ~2 MB) — the same order as `prog_reqs` and `prog_blocks`, which
  already exist. **No new memory class.**
- Further lever, unmeasured: dropping cross-chunk dedupe entirely removes the map. The measured
  `requests_per_block = 1.0038` bounds the extra reads at **<= 0.38%**, and cross-chunk sharing
  is a subset of that. A sorted-merge dedupe would also avoid the hash map while keeping the read
  set identical; neither was measured.
- Cancel interaction: streaming puts reads in flight earlier, so a mid-step cancel discards more
  submitted work. Still bounded by `QD x 4 KiB` = 262,144 B, and the drain path is unchanged.

**Of this study:** 67.25 s + 5.56 s of one core; 158,256 KB peak RSS (cap 650 MiB); scratch well
under 64 MiB; zero cluster, device, network, service or model-data use; nothing committed.

---

## 8. Evidence levels

- **L1 — source-derived or exact integer count.** The row-ID purity derivation (§2.1); every
  counter in §3; the prep phase structure and the order-identity proof (§5.3); the dead
  `prefetch_rows` channel; the Tier-0/Tier-1 defaults.
- **L2 — modelled, assumptions named.** All device times, all consumer times, every break-even
  and tok/s threshold in §6. The dev-CPU prep timings are a real measurement of an **analogous**
  CPU, not the target; treat them as L2 for any target claim.
- **Nothing here is L3 or above.** No L6/L7 evidence exists in this study, and no speed claim is
  made. A passing assertion or a static count is not speed.

---

## 9. Limitations and deviations

1. **Synthetic IDs.** No model data is available, so a synthetic token map satisfies the source's
   own `distinct == compressed_vocab` check (`engram_io.cpp:985-999`). Row IDs stay uniform over
   each column's prime range, which is what the real map produces.
2. **Synthetic histories.** Cold histories are independent per session (A3). A shared-prefix
   workload would look like the repetitive control (§3.5), not like the baseline.
3. **Tier-1 payload elided.** A 32-bit tag stands in for the 272-byte payload to stay under the
   RSS cap. Policy, queues, frequencies and eviction are unchanged.
4. **Device and consumer are modelled, never measured** (A4, A5). `L`, `QD`, embed/layer/chunk
   times are CLI parameters precisely so measured values can be substituted without editing code.
5. **Rank 1 only** is simulated in depth; all three ranks' row totals are computed for comparison.
6. **The prep measurement was added after the plan** and is a deviation from it. The plan listed
   the gather prep as a blocking stage but did not price it; pricing it changed the recommendation
   from the lead window to per-chunk streaming. `PLAN.md` is left unedited on purpose.
7. **Control-plane stages 1-2 were not measured** (chunking, slot order, row-metadata staging).
   They are outside this replay's scope.
8. **One known harness limitation.** The lead arm is throttled to ~73.5 submissions per step
   because it competes with the current step for queue slots. That is a property of the modelled
   queue policy, and it is reported as a diagnosis (§4.1) rather than hidden.

---

## 10. Deliverable 3 — the next discriminating order change

### The change

**Make `gather_8col_progressive_impl` stream per chunk instead of preparing the whole step before
the first submission.**

Concretely: take chunk 0's requests — the contiguous prefix `idx < 8 x 256`, no partition pass
needed — through build, sort by `(row, index)`, group by block, sort blocks by `block`, and
**submit**. Then continue chunk by chunk, deduplicating blocks against already-submitted ones so
the read set stays identical. Defer Engram layer 1's host hash off the first-token path entirely
(it is not needed until model layer 14, 13 layers later).

### Why this one is discriminating

It separates two hypotheses that the rest of the study could not:

- **H1 — the first-token exposure is a device-throughput problem.** Predicts exposure ≈ device
  time, host prep negligible, no ordering change helps.
- **H2 — the first-token exposure is a host-ordering problem at large steps.** Predicts prep
  dominates at 8192 rows and is removable without touching the device.

**Measured: H2 at 8192 rows** (prep 7.66 ms vs device 3.20 ms, 2.4x), **H1 at 512 rows**
(device 3.20 ms vs prep 0.29 ms, 11x). The answer is step-size dependent, and no single
"Engram is/isn't the bottleneck" statement is true for both.

It is also the only one of the five candidates that removes work rather than moving it:

| Candidate | Effect on first-token exposure | Verdict |
|---|---|---|
| **Per-chunk streaming** | **−7.52 ms of 10.86 ms at 8192 rows (69%)** | **handed over** |
| Lead window | −11.6% L0 stall only when the GPU is slow; 0.3% fewer reads | queue-starved |
| Merged layers | 0 (7-digit identical) | no effect |
| Decode-row urgency | +100 us first chunk, +650 ms total stall | strictly worse |
| Tier-1 hot cache | 0.106% served | useless when cold |

### What it does not do, and what to do instead

It does **not** help the 512-row mixed case (4.6%), where the fixed 2048-block chunk-0 read set
dominates. If the coordinator's target is mixed prefill under decode load, **the next step is not
an order change** — it is a device measurement: a 4 KiB random read at QD 64 on the dedicated
Engram NVMe, against the ~270 us bound in §6.3. Below that bound the reads are hidden and no
reordering matters; above it, the lever is fewer reads (block reuse) or a smaller first chunk,
not a different order.

Two follow-ups, in priority order, both bounded:
1. **Measure the target's 4 KiB QD-64 read latency and one step's GPU time at 512 and 8192 rows.**
   Substitute for `L`, `QD`, `S`, `Gc` and re-run `engram_replay` unchanged. This converts the
   §6 L2 statements into L4 component results. Not authorized here.
2. **Wire the dead `prefetch_rows` channel** (`halomesh_engine.h:19,66,77,88`; `ffi.rs:60,200,221,260`).
   This study proves the row IDs it would carry are computable at tokenization time. It is the
   natural place for a future cross-step lead, and it is declared and unused today.

---

## 11. Reproducing this

```bash
# counts (67 s, 158 MB peak RSS)
cd work/mc8 && ./run.sh

# prep measurement (6 s, 13 MB peak RSS)
cd work/mc8
ulimit -c 0; ulimit -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/7 \
  taskset -c 7 g++ -O2 -std=c++17 -Wall -Wextra -o prep_cost prep_cost.cpp
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/7 \
  taskset -c 7 ./prep_cost 200 > prep_cost.txt
```

**Determinism verified:** re-running the replay binary produced a byte-identical `results.txt`
(SHA-256 `fccffaf30200504b1b54d5b0cd7e19f6176d5cf90ba6f0248863141ce201472d` on both runs).
Both programs build with `-Wall -Wextra` and zero warnings.

## 12. Artifacts

| File | What it is |
|---|---|
| `PLAN.md` | pre-implementation plan (unedited; see §9.6) |
| `engram_replay.cpp` / `engram_replay` | the legal-order replay and its binary |
| `prep_cost.cpp` / `prep_cost` | the gather-prep measurement and its binary |
| `run.sh` | build + run under lock 7, core 7, ulimits |
| `results.txt` | full-size replay output (409,600 tokens, 8 sessions) |
| `prep_cost.txt` | prep measurement output (200 reps) |
| `time.txt`, `prep_time.txt` | `/usr/bin/time -v` for each run |
| `manifest.sha256` | checksums of every artifact |