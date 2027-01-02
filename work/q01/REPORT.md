# Q01 concurrency - REPORT

Scope: `work/q01` only. Read-only inputs: `review/cycle/{frontier.md,brief.md,b03,d76,upstream}`
and `review/reference-v8/kernels`. One job on CPU core 12, <=450 MiB, `ulimit -f 16384`.
No device, no network, no HIP build, no Cargo, no install, no listener, no model
invocation, no approval, no deployment, no commit. Worktree source unchanged.

## Verdict

The proposed schedule - independent step cohorts rendezvousing at the same expert tile
across staggered steps, with per-row release instead of a global wait - is **dominated on
weight passes**, and the domination is structural rather than a tuning failure. Three
numbers decide it, all from `out/`:

1. At a fixed tile width, **0 of 143,389** exhaustively enumerated set partitions of a
   dispatch remove a single weight read (`out/impossible.txt`, Part A).
2. Cross-step rendezvous needs more residency than the traffic it saves: worst gap
   **11,913.5 MiB**, **0 of 3,760** reads join below 64 GiB of resident tile capacity,
   and only **280 (7.4%)** join at 64 GiB (`out/residency.txt`).
3. Same-step rendezvous on the mixed step saves **1,840 of 24,160** routed reads
   (**0.937x**) and is **worse than B03's ESRS on the same step (0.760x)**, so it is
   dominated by an existing sibling proposal, not merely by v8 (`out/mixed.txt`).

Per-row release on one lane buys nothing: decode rows still leave at dispatch 79 of 80
and the byte-time wait is unchanged at 169.60 GiB/rank (`out/mixed.txt`). It needs two
lanes, and v8's `PipeTurns::boundary` (`runtime/src/pipeline.hpp:83-95`) is a full
two-lane barrier (`finished == 3`, then both lanes wait on `phase != current`), so the
overlap cannot happen as shipped.

What survives is a different defect, described in section 5: **40-46% of the mixed step's
MoE weight bytes are re-reads of bytes already read inside the same dispatch**, and the
whole question of whether that costs DRAM traffic reduces to one unmeasured hardware
number (L2 capacity against a 5.98 MiB routed bundle and an 11.25 MiB shared bundle).

## 1. What was built, and how to reproduce it

`PLAN.md` was written before any implementation. The prototype is a real host planner, not
a policy sketch: it includes the shipped `hip/selection.hpp` and `hip/grouped.hpp`
**unmodified** via `-I` and fills the real descriptors.

| Artifact (relative to `work/q01/`) | What it is |
|---|---|
| `PLAN.md` | Path/cost, assumptions, expected counterargument, minimal disproof, exactness contract |
| `q01_planner.hpp` | Host planner. Fills the real `hm::DecodeSchedule<16>/<64>`; builds the real `hm_moe_grouped` CSR (`offsets[experts+1]`, `jobs[m*6]`); builds tiles with `hm::expert_tile`; validates with `hm::valid_span` on the whole expert span and `hm::tile_capacity`; ports `build_schedule` including the long job lists at `active[8*Rows-1-i]`; adds `choose_tile(m, max_count, policy)` |
| `q01_exact.hpp` | FP32/BF16 emulator of the native reduction using the shipped `hm::bf16`/`hm::expand`, plus 7 mutants |
| `q01_sched.hpp` | Ports of `prompt_block`, `prompt_partition`, `prompt_tile_end`, `slice_for`/`prompt_shape`, the `emit_ffn`/`do_ffn` path selection and `plan_v8`; candidate schedules `Staggered`, `Rendezvous`, `CrossStep`, `CoResident`, `CoResidentEsrs`, `FullBatchOracle` |
| `q01_main.cpp` | 10 experiments: `layout reads impossible tile spec residency mixed exact isolation cold` |
| `build.sh`, `run_all.sh` | Host-only build and bounded one-job reproduction |
| `out/*.txt` | The 10 result files, all reproduced byte-identically on a clean rebuild |

Reproduction (exactly what was run; `stdbuf -o0` is required because the planner's
validation paths call `std::abort()` and block-buffered stdout would lose the context):

```
cd work/q01 && ./run_all.sh
# which is: ./build.sh ; ulimit -f 16384 ; ulimit -v 460800 ;
#   for s in layout reads impossible tile spec residency mixed exact isolation cold:
#     stdbuf -o0 taskset -c 12 ./q01 "$s" > "out/$s.txt" 2>&1
#   sha256sum q01_planner.hpp q01_exact.hpp q01_sched.hpp q01_main.cpp build.sh run_all.sh out/*.txt
```

Checksums of the delivered state (rebuilt and re-run from scratch; all ten outputs came
back byte-identical to the first run, so the results are deterministic):

```
7456737118431dfd54891f89261fec96e07e173c74eef8447687e8e65135731d  q01_planner.hpp
4debe1d5695bc3aa08aa6222e7ab5d9448afe144d1d9c6b63ad9c7d18d8d2f13  q01_exact.hpp
61dcda12e93114d9fe113f25ca41618f6482b57c332deac560171aed9db66b68  q01_sched.hpp
e6e3233ee4581ff404a159b619effad9870fdcb8dabcb524822c17b3ec6db107  q01_main.cpp
267d38581b9dd3ee588bdb4fb8f2a247dd3b794ec56ba8a8efa94f7ec1c5a74c  build.sh
ff0e3bd66c0c0d3bd88cba3465cc0a1c9ee552630536ce2fd5795bf184cb1e33  run_all.sh
ec64175a60de0ef4e75ac02853d3c259651dcccfe8ed78db6894905957083ae2  out/cold.txt
14ae75675807fd5ccf6792186f7f023221b5b465ae4e137430f73b50b4419943  out/exact.txt
b55511ca5be9fca379c85ffa2f99c9685ce4a32338a38eca6d2aafd9a65c0154  out/impossible.txt
aa63f8bf967af69b06434c9f6f615330ad8de962855bb4b25ce1e786708e4668  out/isolation.txt
4bd484278c988e4a7748997e680fd4726d872c582797d8eb90fea704ab124f75  out/layout.txt
67c6114eef57dc04504ff474708f60639ca3281bee7fe93439aad3e6dd0a0fb2  out/mixed.txt
a5b4f19178d89d35e0dc260325dc39c224d5e64fbf1a2062bb5c056580fc989b  out/reads.txt
9f42975b03c4ebeae1f859c6a018b10aec81528a804b60047c9d83017a79d97b  out/residency.txt
3f03a6230a5aa78bf705adc5da3e4c6bcb035d14898a4cfe7d47d8a6d2e2dbeb  out/spec.txt
5865fd12d2b978cc19e191e0bc62ba6ba1d9cc5a3ffc9078181f103c88d7a572  out/tile.txt
```

## 2. The decisive falsifier

The hypothesis fails for a reason that no amount of scheduling can repair.

**F1 - merging never removes a read at a fixed tile width.** A dispatch of `m` rows reads
`sum_e ceil(c_e / T)` expert bundles per layer, where `c_e` is the number of rows routed to
expert `e` and `T` is the tile width. `ceil` is subadditive and `|union| <= sum of sizes`,
so splitting one dispatch into cohorts and re-joining them at a tile can only add reads.
Exhaustive check over **every** set partition of R rows, R = 4..9, T in {16,32,64}:
143,389 partitions, **0 better**, 51/52/203 equal, the rest strictly worse
(`out/impossible.txt` Part A). This is a proof for small R plus a general inequality, not a
sample.

**F2 - a session cannot be at two layers at once.** A session contributes at most
`1 + kMaxDraftBlock = 9` rows per layer visit (`runtime_internal.hpp:102`,
`kMrFfnMaxRunRows`), and is at exactly one layer at a time. Staggering cohorts therefore
cannot put more rows at a layer than v8 already puts there; it can only spread the same
rows over more dispatches.

**F3 - the residency a join needs exceeds the traffic it saves.** A staged tile survives
only while the bytes streamed since staging stay under a capacity `C_res` (a parameter
here, never a measured hardware value). Two 8-row decode cohorts one step apart:
worst gap **11,913.5 MiB**; **0 joins** at 1 MiB .. 4 GiB; **280 of 3,760** join at 64 GiB.
Same-step, a decode cohort joining a prefill cohort's tiles needs `C_res` above one
prefill layer's MoE bytes (~4.07 GiB): 0 joins at 64/256/1024 MiB, all 1,840 at 4096 MiB
(`out/residency.txt`). One 8-session decode step alone streams 10.95 GiB/rank, so any
residency below that saves zero.

**F4 - the only splits that win do so by changing the tile, not the schedule.** Under v8's
own m-dependent rule (`hm::expert_rows`, `hip/grouped.hpp:107-111`) a partition *can* beat
the single dispatch: 29,358 of 420,000 random partitions do, **all in skew mode**
(`out/impossible.txt` Part B). The cause is that `expert_rows(m)` shrinks the tile as `m`
shrinks and that the 65-row dedup/grouped boundary changes path - a tile-choice defect, not
a scheduling opportunity. Section 5 measures it directly.

**What would overturn this.** F1 and F2 are arithmetic and cannot be overturned. F3 can be
overturned only by a device measurement showing that a staged 5.98 MiB routed bundle
survives >= 11.6 GiB of intervening traffic, which no cache of plausible size does. If
such a measurement existed, cross-step rendezvous would still be capped at 7.4% of reads.

## 3. The quantities the assignment asked for

Weight bytes are counted, not timed. Per rank one routed bundle is 6,266,880 B
(3 x mxfp4[768,5120]) and the shared FP8 bundle is 11,808,000 B (`out/layout.txt`); these
match B03's byte model exactly. `reads/row` below is routed expert-bundle reads per row,
shared excluded.

**Reads per layer per rank, uniform routing, v8 rule** (`out/reads.txt`):

| rows | tile | distinct | routed | shared | MiB/rank | reads/row |
|---|---|---|---|---|---|---|
| 8 | 64 | 45 | 45 | 1 | 280.2 | 5.625 |
| 72 | 16 | 271 | 271 | 2 | 1642.2 | 3.764 |
| 1024 | 16 | 384 | 557 | 16 | 3509.1 | 0.544 |
| 2048 | 64 | 384 | 384 | 32 | 2655.4 | 0.188 |
| 4096 | 64 | 384 | 561 | 64 | 4073.6 | 0.137 |

The 1024-row row is non-monotonic (557 reads at 1024 rows, 384 at 2048) because
`expert_rows` switches 16 -> 32 -> 64 by row count alone.

**Eliminated weight passes vs existing v8.** Cross-step: 0 at every residency below 64 GiB,
280 of 3,760 (7.4%) at 64 GiB. Same-step on the mixed step: 1,840 of 24,160 (7.6%) at
infinite residency. Staggered: 0. Co-resident: 80 fewer routed reads (0.997x).

**Added waits.** A joining cohort waits for the bytes streamed between staging and the
join: worst gap 11,913.5 MiB cross-step, ~4.07 GiB same-step. Staggering and per-row
release add no reads and remove no wait on one lane.

**Mixed 409,600 history, one step = 4096-row prefill chunk + 8 decode sessions, 4104 rows**
(`out/mixed.txt`), GiB/rank of MoE weight bytes:

| schedule | routed | shared | GiB/rank | vs v8 | joined |
|---|---|---|---|---|---|
| v8-ordered | 24160 | 2600 | 169.60 | 1.000x | 0 |
| staggered | 24160 | 2600 | 169.60 | 1.000x | 0 |
| co-resident | 24080 | 2600 | 169.13 | 0.997x | 0 |
| rendezvous (infinite residency) | 22320 | 2600 | 158.86 | 0.937x | 1840 |
| **v8-ordered + esrs256 (strictly best baseline)** | 17200 | 2600 | **128.98** | **0.760x** | 0 |
| co-resident + esrs256 | 17120 | 2600 | 128.51 | 0.758x | 0 |
| full-batch oracle | 22400 | 2600 | 159.33 | 0.939x | 0 |
| full-batch + esrs256 | 15360 | 2600 | 118.24 | 0.697x | 0 |

Rendezvous loses to the strictly best baseline on the same step. The full-batch oracle is
an upper bound that no real schedule reaches, and even it is beaten by ESRS.

**Release point of the decode rows** (byte-time = weight bytes streamed before the row
leaves the MoE stage; under a bandwidth-bound model this is the wait): v8-ordered,
staggered, rendezvous and esrs256 all release at dispatch 79 of 80; co-resident at 78 of
80 (168.87 GiB); the full-batch oracle at 39 of 40. **A row cannot leave a dispatch before
that dispatch finishes, so per-row release only separates cohorts that sit in different
dispatches.**

**Pressure under divergent experts.** 8 sessions with pairwise-disjoint routes: 48 distinct
experts, 48 routed reads, 6.000 reads/row - identical to 1 row. There is no overlap to
exploit, so no rendezvous can help (`out/reads.txt`).

**Cold arrival** (`out/cold.txt`; model output, bandwidth calibrated to the archived
8-session 8.64 tok/s, prefill floor 2.85 s/chunk taken from the archived 283.822 s over
100 chunks):

| schedule | wall | slowest | aggregate | ITL p99 | worst 10 s window |
|---|---|---|---|---|---|
| v8 ordered (serialised) | 296.8 s | 0.337 tok/s | 2.695 tok/s | 2.968 s | 4 tok |
| two lanes (overlapped) | 285.0 s | 0.351 tok/s | 2.807 tok/s | 2.850 s | 4 tok |
| co-resident | 285.0 s | 0.351 tok/s | 2.807 tok/s | 2.850 s | 4 tok |

Slowest-stream ratio **1.041x**. Sensitivity: 1.015x-1.062x across floor 1.73-4.00 s and BW
66-200 GB/s, **except floor 1.73 s with BW 66 GB/s, where two lanes are 0.692x - worse**,
because sharing bandwidth costs more than the serialisation it removes. With 9 rows per
session and 3 accepted drafts: 1.144 -> 1.404 tok/s (**1.23x**), wall 349.5 s -> 285.0 s.

The worst-window figure is the trustworthy one: it follows from the archived prefill floor
alone (2.85 s per chunk => ~3.4 steps per 10 s), not from my bandwidth calibration. **4
tokens in a rolling 10-second window is 1% of the 400-token goal**, and no schedule I
tested moves it. Cold request first event: 296.8 s (v8) vs 285.0 s (two lanes).

**Request never-start.** `kMaxRows = 8192` and `HM_STEP_MAX_SLOTS = 256` bound a step, and a
4096-row chunk plus 72 decode rows fits, so a queued request is **not** starved by the row
budget - it is starved by the prefill floor. A request arriving behind a 409,600-token
prefill waits ~285 s for its first event, and if the queue keeps admitting such prefills a
short request can be starved indefinitely. That is a control-plane admission question, not
a kernel one.

## 4. Exactness, floating point, isolation, and the cost of failure

**Native reduction order is restored, not reassociated.** The planner regroups rows inside
a path and never moves a row between paths, because the paths are not interchangeable:
`hm_moe_persistent_fast` is documented to "Reassociate FP32 projection sums"
(`include/halomesh_kernels.h:154`). Cross-expert reduction in both the dedup and the
grouped path is `sum = 0; for e in ascending expert id: sum += expand(bf16(routed)); store
(sum + expand(bf16(shared)))`, i.e. shared last.

**Bit-identity** (`out/exact.txt`): v8 vs co-resident vs staggered vs tile-aware are
bit-identical on all four cases tested (8, 72, 520, 4104 rows).

**Mutant controls.** Detected: aliased expert, dropped hottest slot, dropped slot 0,
slot-order reduction, shared-first reduction, partial not BF16-rounded. **Not detected:**
reassociated FP32 tree - the BF16 round of each routed partial absorbs a relative change
below 2^-9, so this control does not discriminate. Reported as a bound on the emulator's
power: I cannot prove from source alone that the m1 path is bit-identical to the
dedup/grouped path, and I do not claim it.

**Isolation including cancellation** (`out/isolation.txt`): 0 structural violations, 0 rows
in two dispatches of one layer, 0 rows outside the plan, and a cancelled slot contributes 0
rows. This matches the engine: `step_plan_build` pushes `SlotMeta` for a `kind == 3` slot and
`continue`s before any `RowPlan`, so a cancelled session costs no row and no KV work. The
check is live: a mutant where the cancelled session keeps 2 rows leaks 80 row slots and
produces 1 violation.

**Cost of failure.** If a rendezvous were implemented and the residency assumption were
wrong, the failure is silent and expensive: a cohort would wait for a tile that was
evicted, then read it anyway, so the step would cost the v8 bytes plus the wait. Nothing in
the current design can detect that at run time, which is a second reason not to build it.

## 5. The different viable lever: the repeat-read defect

The mixed step's 169.60 GiB/rank decomposes as 141.01 GiB routed and 28.59 GiB shared. Both
parts contain reads of bytes already read in the same dispatch:

* **Shared:** the shared bundle is one 11.25 MiB tensor, read `ceil(m/64)` times per layer
  (`hip/linear.hip:1901` always launches the shared projection at `Rows = 64`). At
  m = 4096 that is 64 reads per layer where 1 would do. Exact arithmetic: 2,600 shared
  reads, floor 80 (one per dispatch), **2,520 repeats = 27.71 GiB, 96.9% of the shared
  traffic and 16.3% of the step**.
* **Routed:** an expert with `c_e > T` is read `ceil(c_e/T)` times. Bounded arithmetic:
  the 40 prefill dispatches have all 384 experts active, the 40 decode dispatches between 6
  and 48, so the routed floor is 15,600-17,280 and **6,880-8,560 of 24,160 routed reads are
  repeats = 40.2-50.0 GiB**.

Total: **40-46% of the mixed step's MoE weight bytes are re-reads of bytes already read in
the same dispatch.**

Two existing or proposed mechanisms attack exactly this, and they overlap:

* **B03's ESRS** (`b03/oracle.py:223`, `r_max = 256`) stages an expert once and streams rows
  through it. My planner applies `r_max` to routed reads only, so my 0.760x is a **lower
  bound** on B03's own model, which also sets `shared_rpr = r_max`. Recomputed with the
  shared part included, the same step is 17,200 routed + 680 shared = **107.87 GiB/rank =
  0.636x**, and the absolute floor (one shared read per dispatch, one read per active
  expert) is 101.03 GiB = **0.596x**.
* **A tile-width rule** (`out/tile.txt`): pick the smallest shipped tile in {16,32,64} that
  holds the busiest expert, instead of `hm::expert_rows(m)`. `grouped_project` is already
  instantiated for all three (`hip/linear.hip:1903-1909`), `reads(T)` is non-increasing in
  `T`, so this is **never worse** than v8: 1.000x at 72/128/256/512/2048/4096 uniform,
  1.046-1.482x zipf, 2.142-3.283x skew, 1.398x at 1024 uniform. It needs no new lane, no
  new collective and no schedule change. It is a no-op on the 4096-row prefill chunk
  (tile already 64) and a no-op on a pure 8-session decode step (all 45 experts have
  `c_e = 1`, shared read once per layer, zero repeats).

Where `c_e > 64` ESRS dominates the tile rule, so they are alternatives, not additive. If
ESRS is going to be built, the tile rule is subsumed and should not be built.

**The one measurement that decides whether any of this is worth building.** Every repeat
read is a re-read of a bundle that was streamed a few milliseconds earlier, and tiles of
the same expert are adjacent in `s.tiles` (`hip/linear.hip:1484`), so the repeats are
precisely the loads most likely to be served by cache. The lever pays **iff** the L2 is
smaller than one routed bundle (5.98 MiB) for the routed part, and smaller than one shared
bundle (11.25 MiB) for the shared part. No L2 figure appears anywhere in my allowed inputs
and I will not guess one. That single number converts the 40-46% repeat fraction into a
real traffic saving or into zero, and it is a device measurement, not a model.

**One smallest next implementation** (dev machine, GPU, nothing else):

1. Fixed 4096-row prefill chunk, fixed routing, measure the MoE stage time at
   `Rows` in {16,32,64} for the routed projection and at a shared `rows_per_read` of
   {64,256}. This measures the L2 question and the lever's payoff in one sweep.
2. Bitwise-compare the three outputs. The source argues tile-shape invariance - each output
   element has exactly one accumulator, the K loop runs ascending in `z` then `b`, the
   thread->element map is injective for all three `Rows`, and the E4M3 activation group is
   32 columns in every branch - and my emulator agrees, but **that is a source argument
   plus an emulator, not a device proof**, and the lever may not be called lossless until
   the bitwise comparison passes.
3. If it passes and the sweep pays, the change is: add a tile field to `hm_moe_grouped`,
   set it host-side from `host_gate_ids`/`host_job_rows` (`runtime_internal.hpp:1382-1385`,
   already on the host, so no device readback), and use it at **both** `expert_rows` call
   sites - `hip/linear.hip:1476` (device schedule) and `hip/linear.hip:1903` (host
   launcher). They must agree, or the tile count and the launched shape disagree and the
   result is wrong. No new workspace is needed: `hm_moe_grouped_scratch_bytes` sizes tiles
   by `hm::tile_capacity` (`hip/linear.hip:1452`), which is >= `tile_limit` for v8's tile,
   and a wider tile needs no more tiles; `grouped_project` already guards `blockIdx.y <
   count` and `task < count*cols`.

**Falsifiable conditions for 3x, and why this mechanism is incremental.** 3x on MoE weight
bytes needs all three of: the routed tile moving 16 -> 64, routing at least as skewed as my
degenerate "skew" mode (routed 4.0x, total bytes 3.283x once the unchanged shared reads are
included), and the stage being weight-bandwidth-bound rather than occupancy-bound at the
smaller tile count. Under zipf routing the same mechanism is **1.05-1.48x**, i.e.
incremental. For the two-lane lever, 3x on the slowest stream is arithmetically
unreachable while a 409,600-token prefill is in flight: two-lane overlap can only recover
the decode work the ordered path serialises, which is 11.8 s of a 296.8 s wall (1.041x).

## 6. Secondary levers

* **More rows per layer visit** (d76's draft allocation). This is the only lever that helps
  a pure 8-session decode step, and the breakeven acceptance is high because 8 sessions
  already saturate the expert set: 0.90 accepted drafts at D=1, 1.62 at D=2, 2.25 at D=3,
  3.25 at D=5, 4.60 at D=8 (`out/spec.txt`). Below breakeven, drafting costs more expert
  reads per emitted token.
* **Admission.** Not admitting a 409,600-token prefill while 8 sessions decode. The row
  budget already permits the mix, so this is purely a scheduling-policy decision in the
  control plane, and it is the only thing that changes the 4-tokens-per-10-s window.

## 7. Evidence level and the four-dimensional contract

Level: **L1 (math) + L2 (simulation) + L3 (host prototype)**. Nothing here is L4 or above.
No simulation, passing check or static count in this report is a speed claim, and no
absolute tok/s in `out/cold.txt` is a measurement - those are model outputs at a bandwidth
calibrated to an archived figure.

Four-dimensional contract status. Nothing was implemented in the engine, so no dimension
changed; what a future implementation must report together is:

1. **TTFT** - cold, warm-prefix, queued under decode load. The mixed step is the queued
   case, and it is where v8 serialises.
2. **Decode tok/s** - solo, concurrent aggregate, slowest-stream floor, ITL p99. Measured
   here only as ratios: 1.041x (1.23x with drafting) slowest-stream for two lanes.
3. **Cold prefill tok/s** - short through long context. Untouched by any lever here; the
   2.85 s/chunk floor dominates every cold number.
4. **Exact lossless parity** - greedy and `temp > 0` sampled. Bit-identical in the emulator
   for the schedules tested; the FP32-reassociation mutant is undetectable through the BF16
   boundary, so the emulator's power is bounded.

## 8. Assumptions

* A1. A session contributes at most 9 rows per layer visit and is at one layer at a time.
  Source: `kMaxDraftBlock = 8`, `kMrFfnMaxRunRows = 9`.
* A2. A staged tile survives only while bytes streamed since staging stay under `C_res`.
  `C_res` is a parameter, never a measured value; I report the capacity each mechanism
  *requires*.
* A3. Cost is attributed by weight bytes read, and everything is reported as a ratio
  against v8 so the unknown sustained bandwidth cancels.
* A4. Routing modes (uniform / zipf / skew / disjoint) are synthetic generators with fixed
  seeds, not observations of a real model's gates. No unknown future target token is used
  anywhere; no test selects a proposal using a continuation.

## 9. Limitations and blockers

1. **No device.** No measured L2 or DRAM residency, no measured sustained bandwidth, no
   kernel timing. Every performance statement is a logical read count, a byte count, or a
   labelled model output.
2. **The archived 409,647-token cold first event (283.822 s) does not state its
   concurrency** in my allowed inputs. If it was solo, the concurrent prefill floor is
   higher than 2.85 s/chunk and every cold rate in `out/cold.txt` is optimistic.
3. **Dependency: does the shipped control plane ever put a prefill slot and a decode slot
   in the same step?** The engine supports and serialises it - `prompt_partition` returns
   `{rows, true}` when `runs.size() > 1` and any run's slot has `kind == 1`
   (`runtime_internal.hpp:1921-1932`), and the ordered loop runs each tile through all 40
   layers before the next tile (`forward.cpp:2182-2199`). If the gateway never mixes them,
   the ordered stall does not exist, the two-lane lever's benefit is exactly zero, and the
   mixed-step table describes a state the system never enters. This is a one-line check in
   the control plane, which is outside my allowed inputs.
4. **Repeat-read savings are an upper bound.** All of the tile rule's and ESRS's win
   consists of eliminating repeat loads, which are the loads most likely to be cache hits.
   See section 5.
5. **The FP32-reassociation mutant is not detectable** through the BF16 boundary in my
   emulator, so path interchangeability is neither proven nor disproven here.
6. `out/cold.txt` reports ITL p50 = 0 under drafting by construction (all tokens of a step
   become visible together in the model); p99 is the meaningful tail, and the p50 is a
   modelling artifact, not a result.

## 10. Review status

No self-approval. Nothing merged, approved or deployed. Mandatory independent review,
[Local workflow details omitted.]
their own blind test rather than trusting the numbers above. The two most useful things to
attack are the L2 question in section 5 (which decides whether the recommended lever is
worth anything) and the dependency in section 9.3 (which decides whether the two-lane
lever is worth anything).