# B03 REPORT — expert-local data reuse across simultaneous routed rows (v8)

[Local workflow details omitted.]
no runtime edits, no network. No web reads were needed: the assigned upstream
snapshots were sufficient. No commit, no PR.

**Every number below is a logical source-layout read or byte count from a CPU
model. None of it is measured DRAM traffic and none of it is a speed claim.**

## 1. Verdict first

The reuse the task asks for **already exists in v8** for the decode shapes the
shared goals care about, and it is close to saturated there.

- At 1/2/4/8 sessions the proposed transformation changes **nothing**: the
  existing dedup path already serves each distinct routed expert from a single
  read, and a decode step can never span two dedup chunks (§4, proved).
- Under uniform routing, 8 simultaneous sessions buy only **1.17x** fewer
  expert reads per token than a solo session (6.00 vs 7.00). 384 experts is
  simply too large relative to 6x8 routes. That is a property of the model, not
  of the engine.
- The transformation pays only where rows per expert exceed the 64-row tile,
  which happens in the **grouped** path: one 4096-row prefill chunk drops from
  4,079.5 MiB to 2,475.2 MiB of logical weight reads per rank (**1.65x**), and
  a fully skewed chunk drops **4.00x**.
- Two of my pre-registered expectations were wrong (§8). One of them was wrong
  in the transformation's favour.

## 2. The invariant that makes any regrouping legal

v8 fixes the per-row reduction order in the public kernel ABI and implements it
identically in all three MoE paths:

- `halomesh_kernels.h:154` — "Reassociates FP32 projection sums. Keeps BF16
  boundaries and **ascending ID order, shared last**."
- `halomesh_kernels.h:170` — `float *y; // [m,k], ascending expert ID, shared last`
- `halomesh_kernels.h:178-179` — grouped: "Sum in ascending ID order, then add
  the shared FP8 expert."
- `linear.hip:2387-2399` `dedup_reduce`: `sum += expand(s.partial[...])` walked
  in `schedule->order[r]` slot order, then `+ expand(s.partial[i])` for shared.
- `linear.hip:900-919` `persistent`: per `e`, re-selects the e-th smallest
  routed id, `out += expand(bf16(sum))`, shared (`id == p.experts`) last.
- `linear.hip:1489-1492` `grouped_schedule`: `s.order[r] = expert_order(...)`.
- `selection.hpp:97-111` `expert_order`: packs route slots in ascending expert
  ID order and returns `UINT32_MAX` for non-distinct or out-of-range ids.

So the order is a function of **the row's own route ids only**. It does not
depend on how rows are grouped into lists, tiles or chunks. Therefore regrouping
rows is order-preserving if and only if (a) each per-slot contribution is
produced by the same arithmetic, and (b) the final per-row sum walks that exact
sequence. Gradients are irrelevant, as the task notes: this is forward-only and
nothing is accumulated across rows.

## 3. What v8 reuses today, per rank

Each rank holds one third of the expert intermediate dimension:
`loader.cpp:609-640` splits the global 2304 rows of w1/w3 and 2304 columns of
w2 by `split32_extents` into **768 each**, and `do_ffn` passes
`p.hidden = kMoeInter/3` (`forward.cpp:1606`). All 384 routed experts plus the
shared expert are present on every rank. Routing is replicated: the gate is
row-sharded and `allgather_columns(..., ShardSplit::Rows)`
(`forward.cpp:1518`) gives every rank identical logits and identical routes.
The MoE output is a genuine rank partial, summed by an RDMA allreduce
(`collectives.cpp:472-499`).

Rank-local bytes (re-derived here, matching d55 §3):
routed MXFP4 matrix 2,088,960 B, routed bundle 6,266,880 B (U2 no-exception
5,990,400 B); shared FP8 matrix 3,936,000 B, bundle 11,808,000 B; native BF16
shared bundle 23,592,960 B.

| Path | Selector | Routed reads | Shared reads |
|---|---|---|---|
| M1 persistent | `tile.original <= 1` | 6 per row, no cross-row dedup | 1 per row |
| dedup | `tile.original` 2..64 | one per **distinct** expert | 1 (FP8) |
| grouped | `slice.original >= grouped_min` (65) | `sum_e ceil(rows_e / expert_rows(m,experts))` | `ceil(m/64)` |

Sources: `forward.cpp:1530,1579-1619`; `linear.hip:1458-1498` (tile prefix scan),
`linear.hip:1900-1901` (`if constexpr (Shared) launch<64>()` with
`grid.y = (m+63)/64`), `linear.hip:1949-1997` (`build_schedule`),
`grouped.hpp:132-135` (`expert_rows`).

## 4. A decode step can never span two dedup chunks

`do_ffn` selects grouped on `slice.original >= 65`. For a decode step
`rows == slice.original`, so `rows > 64` implies grouped. When
`slice.original <= 64`, `ProjectionSlice::tile(0,64)` returns
`{min(64, original), 0}` and `cnt = min(original, rows) = rows`, so the chunk
loop runs exactly once (`runtime_internal.hpp:1861-1872`,
`forward.cpp:1580-1583`). YOCO only ever makes `rows < original`.

Consequence: **cross-chunk dedup coalescing has no reachable application.** I
dropped that sub-transformation rather than carry it as a speculative lever.

## 5. The transformation: ESRS

**Expert-Stationary Row Streaming.** Replace "for each row-tile of expert e:
stage the weight panel, consume the tile" with "for each expert e: stage the
weight panel once, stream every row-job routed to e through it", bounded by
`R_max` rows per staging so per-block work stays finite.

Three constraints it must respect, all checked in the tests:

1. The WMMA tile shape is unchanged (`tile_rows` identical), so no
   intra-projection reduction order moves. Only the number of rows served by one
   weight staging changes.
2. The row set and the route set are identical.
3. No row's staged expert may differ from its own route id.

A weight panel is `grouped_bn` (64 or 128) output columns by the panel K-block
(64 or 128), i.e. 1-4 KB of MXFP4 plus scales (`linear.hip:1574-1577`), so it
fits LDS comfortably. The reason the current code cannot widen the window is
loop order, not capacity: `grouped_project` maps one block per
(tile, column-block) pair. The cost is that per-block work grows from 64 rows to
`R_max` rows and blocks become uneven.

## 6. Results

### 6.1 1/2/4/8 sessions, plain decode, per rank

| S | mode | path | routed | shared | reads/token | MiB/rank |
|---|---|---|---|---|---|---|
| 1 | any | m1 | 6 | 1 | 7.00 | 47.1 |
| 2 | uniform | dedup | 12 | 1 | 6.50 | 83.0 |
| 2 | zipf | dedup | 10 | 1 | 5.50 | 71.0 |
| 2 | skew | dedup | 6 | 1 | 3.50 | 47.1 |
| 4 | uniform | dedup | 24 | 1 | 6.25 | 154.7 |
| 4 | skew | dedup | 6 | 1 | 1.75 | 47.1 |
| 8 | uniform | dedup | 47 | 1 | **6.00** | 292.2 |
| 8 | zipf | dedup | 31 | 1 | 4.00 | 196.5 |
| 8 | skew | dedup | 6 | 1 | **0.88** | 47.1 |
| 8 | disjoint | dedup | 48 | 1 | 6.12 | 298.1 |

ESRS is byte-identical to the actual path in every row of this table.

Readings:

- **Skew vs disjoint is the whole story.** Identical routes across 8 sessions
  give 8x fewer reads per token; disjoint routes give slightly *more* than
  uniform. The engine cannot create overlap that the router does not produce.
- Under uniform routing the 8-session gain over solo is 7.00 -> 6.00, i.e.
  1.17x. The analytic expectation for 48 routes over 384 experts is
  `384*(1-(1-1/384)^48) = 45.1` distinct; the oracle measures 47 at seed 1 and
  averages 45.6 over 40 seeds (range 42-48).
- `disjoint` (6.12/token) is worse than `uniform` (6.00/token), which is the
  expected signature of a pure birthday-problem effect with no residual
  structure.

### 6.2 8 sessions with a drafter (rows = 8*(D+1))

| D | rows | mode | path | routed | shared | ESRS routed | ESRS shared |
|---|---|---|---|---|---|---|---|
| 0 | 8 | uniform | dedup | 47 | 1 | 47 | 1 |
| 3 | 32 | uniform | dedup | 145 | 1 | 145 | 1 |
| 7 | 64 | uniform | dedup | 234 | 1 | 234 | 1 |
| 8 | 72 | uniform | **grouped** | 255 | 2 | 255 | 1 |
| 8 | 72 | skew | **grouped** | 30 | 2 | **6** | 1 |
| 15 | 128 | skew | grouped | 48 | 2 | **6** | 1 |

The path flips from dedup to grouped at D=8 (72 rows >= 65). That is the first
shape at 8 sessions where ESRS does anything: 5x fewer routed reads under skew,
and one shared read instead of two. Under uniform routing at 72 rows the routed
side does not move, because 72 rows over 384 experts is ~1.1 rows per expert.

Note this threshold is **not** a free tuning knob: grouped and dedup use
different kernels with different intra-projection reduction trees, so lowering
`grouped_min` to keep verify batches on dedup would change token outputs. It is
a correctness-relevant constant, not a performance one.

### 6.3 One 4096-row grouped chunk, per rank

| mode | R_max | routed | shared | MiB | vs actual | max rows/staging |
|---|---|---|---|---|---|---|
| uniform | actual | 562 | 64 | 4079.5 | 1.00x | 64 |
| uniform | 128 | 384 | 32 | 2655.4 | 1.54x | 128 |
| uniform | 256 | 384 | 16 | 2475.2 | **1.65x** | 256 |
| uniform | 1024 | 384 | 4 | 2340.0 | 1.74x | 1024 |
| zipf | actual | 641 | 64 | 4551.7 | 1.00x | 64 |
| zipf | 256 | 428 | 16 | 2738.1 | 1.66x | 256 |
| skew | actual | 384 | 64 | 3015.7 | 1.00x | 64 |
| skew | 256 | 96 | 16 | 753.9 | **4.00x** | 256 |
| skew | 1024 | 24 | 4 | 188.5 | **16.00x** | 1024 |

Route-concentration sweep at 4096 rows, routed reads only:

| zipf alpha | distinct | actual | ESRS-256 | ratio |
|---|---|---|---|---|
| 0.0 | 384 | 562 | 384 | 1.46x |
| 0.5 | 384 | 535 | 390 | 1.37x |
| 0.8 | 384 | 588 | 410 | 1.43x |
| 1.1 | 384 | 641 | 428 | 1.50x |
| 1.5 | 376 | 689 | 440 | 1.57x |
| 2.0 | 270 | 612 | 346 | 1.77x |

The uniform case is **not** flat, which surprised me: mean rows per expert is
64, exactly the tile height, so roughly half the experts spill into a second
tile and the actual path reads 562 matrices instead of 384. ESRS removes the
spill. The gain is therefore a tile-boundary effect first and a skew effect
second.

### 6.4 Route overhead

The gate is row-sharded (128 of 384 rows per rank, BF16, 5120 wide), so the
local gate weight is 1,310,720 B per rank per step. `linear()` uses GEMV at
`m == 1` and GEMM otherwise (`linear.hip:636-650`), so the gate weight is read
**once per step**, not per row. The logit allgather moves 1,536 B per row.

| S | route bytes/rank | expert bytes/rank | route share |
|---|---|---|---|
| 1 | 1,312,256 | 49,409,280 | 2.66% |
| 8 | 1,323,008 | 306,351,360 | 0.43% |

ESRS changes none of this: same gate, same rows, same routes. The residual
route cost is the selection kernel's serial 6-step argmax chain per row
(`router.hpp`), which is latency rather than bytes and which I did not model.

### 6.5 Tile re-reads

Grouped routed reads are `sum_e ceil(rows_e / expert_rows(m,experts))`, so
re-reads scale with concentration, not with distinct experts. At 4096 rows,
`expert_rows` returns 64 (`grouped.hpp:132-135`), and the measured excess over
the distinct count is 178 reads at alpha=0 and 257 at alpha=1.1. The shared
expert is re-read `ceil(4096/64) = 64` times, i.e. 755,712,000 B against
3,521,986,560 B of routed reads: **17.7%** of one uniform chunk's logical
weight traffic spent re-reading a single expert.

### 6.6 Critical rank and stragglers

**There is no routing-induced critical rank in v8, and that is a design
property worth protecting.** The intermediate split is 768/768/768 and routing is
replicated, so all three ranks read exactly the same expert set. The oracle
asserts this for uniform, zipf and skew.

The control shows what would break it: under contiguous expert ownership
(`e // 128`) the same routes give a max/mean rank load of **>1.5x** for zipf
and <1.1x for uniform. So an expert-parallel variant of ESRS would import
routing-dependent stragglers. **Recommendation: keep the column-sharded TP; do
not move expert ownership to ranks to get reuse.**

Block-level stragglers do change: the maximum rows per weight staging rises from
64 (actual) to `R_max` (256 by default), so a hot expert's blocks become 4x
longer while the block count falls. `R_max` is the knob that trades traffic
against tail imbalance, and it is the parameter an implementation must sweep.

## 7. Exactness: differential, controls, and one uncomfortable finding

`test_oracle.py` (38 tests, all passing) checks:

- **Bit-identical outputs.** ESRS vs the actual plan, for uniform/zipf/skew at
  128 and 4096 rows, `np.testing.assert_array_equal` on every row.
- **M1 and dedup agree bit-for-bit** on the same row and route, which is what
  makes the two paths interchangeable for a row.
- **Structural check.** Every row must end up with exactly its own six routed
  slots staged against its own expert ids, plus one shared slot.

Negative controls, each required to be caught:

| Mutant | Caught by |
|---|---|
| reduction in topk slot order instead of ascending id | numeric differential |
| shared expert added first | numeric differential |
| weight panel staged from the neighbouring expert | numeric differential |
| largest routed slot silently dropped | numeric differential |
| small slot silently dropped | **structural check only** |
| reuse window claimed as 256 but staged at 64 | executed-vs-claimed ledger |

The uncomfortable finding: **a dropped slot can be numerically invisible.**
Dropping slot 0 of row 0 changed no output bit in **6 of 20 seeds**, because a
BF16 term at 2^-20 added to a partial sum dominated by 2^+20 is absorbed by
FP32. A float differential alone is therefore not a sufficient exactness check;
the structural dispatch check is mandatory. The same reasoning applies to the
real system: a silently skipped expert is not guaranteed to change a token.

The second finding is a trap in the other direction: with a narrow dynamic range
the seven-term FP32 sum is **exact**, so a wrong reduction order is also
undetectable. My first model used uniform-magnitude contributions and both
order mutants passed. I had to widen the synthetic dynamic range to 2^-20..2^+20
before the controls bit. A synthetic test that does not reproduce the real
dynamic range will silently bless a wrong order.

## 8. Pre-registration outcome

`PLAN.md` §5 predicted: "ESRS is worth ~0 at 1/2/4/8 sessions and its value is
confined to prefill (shared re-reads and skewed routed tiles)."

- **Confirmed** for 1/2/4/8 sessions: exactly zero, and provably so (§4).
- **Falsified** for "skewed routed tiles only": uniform 4096-row chunks gain
  1.46x on routed reads alone, because the mean rows per expert equals the tile
  height and half the experts spill. The tile-boundary effect dominates at low
  skew.
- **Falsified** for "prefill only": an 8-session verify batch with D>=8 crosses
  into grouped and does benefit.

The 1/2/4/8-session part of the prediction was the load-bearing one and it held.

## 9. Comparison with the assigned upstream snapshots

Read-only, never executed. Revisions: Strata `464a7bd`, DeepInfer `cdd32f0`,
FreeToken `36ef113`, ktransformers `ae67a6b`.

- **DeepInfer** (`deepinfer/model_executor/models/v4_modules/moe.py`) is the
  closest comparable design and it makes the opposite parallelism choice:
  `n_local_routed_experts = n_routed_experts // ep_size`, plus
  `n_redundant_experts` written by `model_loader._configure_moe_redundancy`
  and an EPLB policy (`tests/models/test_eplb_policy.py`). Expert parallelism
  is exactly the design that needs redundant replicas and a balancer to control
  the critical rank — the cost v8's column-sharded TP does not pay. Its
  `ReplicatedSharedExpert` and replicated gate match v8's choices.
  `mlp.py:115-140` `_grouped_gemm` calls
  `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` with a
  `psum_num_recv_tokens_per_expert` contiguous layout: tokens are permuted so
  each expert's rows are contiguous, then a grouped GEMM tiles M internally.
  That is the same tile-level weight reuse v8 has. **None of the four engines
  regroups rows to widen the window beyond one tile; they all rely on tile-level
  reuse.** ESRS is the differentiator, and its cost is block skew.
- **FreeToken** takes a different route to the same goal: a global LRU expert
  slot cache (`python/freetoken/moe/offload_cache.py:136`,
  `offload_kernels.py:9,41`) with CPU-GPU co-execution. That is **cross-step**
  reuse by caching, not within-dispatch regrouping. It is complementary: a cache
  wins when the working set of hot experts fits in spare RAM, regrouping wins
  when it does not. I did not model the cache.
- **ktransformers / kt-kernel** is CPU MoE (AMX/AVX/KML) with per-format
  accuracy gates (`kt-kernel/test/per_commit/test_moe_rawint4_accuracy.py`,
  `test_moe_gptq_int4_accuracy.py`) — a useful precedent for gating a new MoE
  kernel on accuracy rather than on speed.
- **Strata** is a desktop Metal/SYCL engine. I inspected only its top level and
  `engine/` directory listing; I did not search it exhaustively and found
  nothing bearing on expert reuse across rows.

## 10. Testable implementation plan

Not implemented. Nothing outside `work/b03/` was touched.

1. **Device ledger first, no behaviour change.** Port d55's opt-in kernel-side
   cumulative read counter so per-step routed/shared matrix reads are
   measurable without a new host-device sync. Gate: counts match the oracle's
   `executed_reads` on a captured route set for M1, dedup and grouped.
2. **Grouped shared expert, R_max only.** Smallest slice: change the shared
   launch from 64-row tiling to `R_max`-row staging. Expected at m=4096:
   64 -> 16 shared reads. Gate: bit-identical greedy tokens against the
   unmodified build on the four scored cases, plus identical `expert_order`
   schedule bytes.
3. **Grouped routed lists.** Same change for routed lists, `R_max` swept over
   {64,128,256,512}. Gate: same token parity; measure the tail. Reject if p99
   ITL at 8 sessions regresses while mean improves.
4. **Never touch the dedup path.** It is already optimal for rows <= 64 and
   cannot span chunks. Any change there is churn.
5. **Do not lower `grouped_min`.** It changes which kernel runs, and the two
   kernels are not bit-identical.
6. **Do not move to expert parallelism** to get reuse (§6.6).
7. **Instrument the block-tail**, not just the mean: `R_max` is only safe if
   the longest staging does not dominate the step.

## 11. Limitations and unknowns

- Logical reads only. No cache, L2, coalescing, LDS, DRAM or wall-clock model.
  A 1.65x reduction in logical weight reads is **not** a 1.65x speedup.
- Activation traffic is unchanged by ESRS and was not modelled.
- The intra-projection arithmetic is treated as an opaque pure function of
  (row, expert, route). That is correct for this question because ESRS does not
  move any intra-projection order, but it means the oracle cannot detect a
  change *inside* a projection.
- The hardware dot2/FMA rounding model is not reproduced; the oracle reasons
  about operation order, not silicon rounding.
- Whether an `R_max`-row staging actually keeps the panel resident across that
  many rows on gfx1151 is unverified. That is the single assumption that, if
  false, makes the whole gain vanish.
- Prefill rows and decode rows in one step were not traced to a conclusion; the
  mixed-step path (`forward.cpp:2853-2857`, `mixed_plain_steps`) needs its own
  look.
- The dual prefill lanes (`forward.cpp:2010-2055`) each dispatch MoE over
  disjoint row ranges, so a hot expert is plausibly read once per lane. I did
  not model it; it is the largest unexamined reuse gap.
- No target, no hardware, no independent reproduction. Level: **L2 simulation**.

## 12. Artifacts

All under `work/b03/`, relative to the worktree root.

| File | sha256 |
|---|---|
| `PLAN.md` | `e32bc8c4cad43adf1e79a21cabde4238b3cbd06ea7fe9e95f018f7831736da34` |
| `oracle.py` | `c81d42696f704880a936479472ebb2474f0e358cae9664d13811940dd6c429e9` |
| `test_oracle.py` | `84f410bc3ad9e95ab08f9b661644c334c355c3682149456a177e40ed3f47489f` |
| `run_sweep.py` | `1f677b5f6f71f2deed46f79458a65a2806f048f60e5d6163c8fbb4c1a1e0babf` |
| `reproduce.sh` | `5a91f1b3f2fe0b1c3dae481df6bca1bc49cb79eb861c8d0b2e48c7cbd66c489a` |

Command: `sh work/b03/reproduce.sh`
(`PYTHONDONTWRITEBYTECODE=1 taskset -c 6 python3 -m unittest -v test_oracle`,
then `python3 run_sweep.py`). Result: **38 tests, OK**, 3.9 s on core 6.
