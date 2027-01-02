# Y04 REPORT — parallel DSpine2 tail plan (frozen pass-1 predecessor guesses + exact fallback)

Assignment: Y04, inputs `reference-v8/kernels` and `cycle/y03/y03_predtable.cpp` only,
writes under `work/y04` only. No HIP build, no network, no external agents, one job on core 10.
**Nothing here is a speed measurement.** Every number is a count (rounds, wire bytes, launches)
produced by a host cost model, or a bitwise comparison inside a structure-preserving emulator.

## 1. Verdict

A production-shaped plan exists and is **exact**: the DSpine2 tail's per-depth chain
(activation -> sharded down-projection AllReduce -> RMS align -> candidate-score reduction ->
host selection -> inline agreement) can be collapsed into **one** batched down AllReduce and
**one** batched score reduction for all depths, because a depth's row depends on the previous
depth only through a `GU_e[prev_tok]` row lookup, and `prev_tok` is always drawn from the
pass-1 shortlist that is frozen before the walk starts.

The win is real in rounds and **conditional on a hit rate that this environment cannot
measure**. At 3x, the condition is tight: `J >= 7` and hit rate `>= 0.944` solo,
`J = 8` and `>= 0.958` at eight sessions, greedy only. Sampled mode can never reach 3x on
rounds at any depth the engine uses (1.92x at `J=8`). No device patch was possible without a
HIP build, so the deliverable is the real host planner/adoption loop plus a deterministic shim.

## 2. Artifacts, command, checksums

| file | sha256 |
|---|---|
| `work/y04/y04_tail_plan.cpp` | `be54c9caeb61500b00fdf37652094edf4bc185fe8861170f3a18efbf33358e05` |
| `work/y04/PLAN.md` | `16252032ae96c81eb3ab87ab8fcd47d41b73a62bf9dc6da3f4224a26e061135b` |
| `work/y04/run.sh` | `d4f437eb290867b4199d1302ae7651e308d1e8bc069ec4014be1bf4e2edfe833` |
| `work/y04/out.exact.txt` | `8103712cc06a441c4a99adf565b71088cc3ba8694ddbdfa1f719d5b660ec6627` |

    cd work/y04 && ./run.sh                  # builds with g++ -O2 -std=c++20, runs taskset -c 10
    taskset -c 10 ./y04_tail_plan --shim=wmma|blind|wrongowner

`./run.sh` exits 0 with **21/21 checks passing**. Each negative control must fail and does:
`wmma` 4 failures, `blind` 2, `wrongowner` 4. (`blind` cannot fail the solo cases: with one
tail depth there is no miss to mis-adopt.)

## 3. Why it is exact, and the one hard limit

Per-row bits must not move. Read from source, not assumed:

* `hip/dense.hip:88-217` `dense_rows<M>`: `acc[M][4]` with `acc[r][j%4] = fma(w[j],a[j],acc[r][j%4])`,
  K loop `step = lane; step < k/8; step += 32`, `dense_sum(acc[r])`, then a descending XOR
  butterfly. Row `r`'s arithmetic is independent of `M`.
* The `M > 8` branch (`__shfl_xor` 16,8,4,2,1) and `sum_wave<32>` (`hip/wave.hpp:52-61`: 16, 8, 4,
  then DPP `quad_perm[2,3,0,1]` = xor 2 and `quad_perm[1,0,3,2]` = xor 1) are the **same tree in
  the same order**, so `M<=8` and `M>8` agree bit for bit.
* `hip/dense.hip:690`: the row-dot path is used only for `m <= 16`; above that
  `launch_prefill` switches to `persistent_prefill` (WMMA tiles). **Batch width is capped at
  16 rows per down-projection launch.** This is the constraint the whole plan is shaped around.
* `dspine2_cand_dot` reduces per `(row, candidate)` wave; `k_dspine2_tail_rms_align` and
  `k_dspine2_tail_step_act` are per-row blocks with fixed intra-block trees.
* `transport/src/reduce3.hpp`: `rank_add(rank_add(p0,p1),p2)` in rank order, identical in the
  scalar and AVX-512 paths, and `reduce_span` orders `p[]` by rank id in both the one-round
  (`rdma_fabric.cpp:3825-3851`) and two-round (`:4100-4230`) protocols. **Crossing the
  65536-byte mode threshold does not move any element's bits.** T6 confirms this in the shim.

No factorization, no re-quantization, no change to activation, BF16 rounding, lane order,
candidate order, selected rank, sparse Q, RNG, stopping, collective order or scratch lifetimes.
Depth 1 needs no guess: its predecessor is the agreed slot-0 token.

**Residual risk, not hidden:** `dense_sum` and `block_sum` bodies were not read. The argument
only needs them to be `M`-independent, which the launch structure implies, but I did not
prove it.

## 4. Measured shim results

| test | result |
|---|---|
| T1 greedy, bs=1 and bs=8, ragged depths | plan == original, bit for bit (h_corr, scores, sparse Q, tokens); identical collective sequence on all 3 ranks |
| T2 sampled with per-rank libm skew | identical tokens; adoption takes depth `j`'s token from rank `j mod 3` |
| T3 adversarial guesses (`GuessMode::Worst`) | exact; 3 hits / 4 misses; plan 15 rounds vs original 23 |
| T4 invalid ids in the shortlist + exact score ties | exact; collective order intact |
| T4b whole candidate row invalid at depth 2 | both return status 2, both adopt 2 of 8 slots, no rank left waiting |
| T5 rank-divergent guess sets | refused before any collective; plan is invariant to the pass-1 candidate wire order |
| T6 one 4-row collective vs four 1-row collectives | h_corr and scores bit-identical |

Cost of a *bad* hit rate, measured: T1 bs=8 with the shim's synthetic ~48% hit rate gives
**plan 39 rounds vs original 30** — the plan is 30% worse. T4b shows the abort case: the plan
spends 442,464 B/rank and 53 launches to reach the same early error the original reaches in
98,384 B and 8 launches.

## 5. Cost model, real geometry (counts only)

`kHidden=5120`, `k_cand=1024`, mode threshold 65536 B (`collectives.cpp:16`,
`runtime_internal.hpp:144`), inline exchange <= 96 B (`halomesh_transport.h:73`).
One-round collectives send the full payload to both peers (2x); the RS+AG and two-round
protocols send ~1x in two phases.

| bs | J | P | orig rounds | orig wire/rank | orig launches | plan r(h=1) | r(h=.8) | r(h=.5) | plan wire(h=1) | plan launches |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 1 | 23 | 344,264 | 28 | 6 | 10 | 15 | 200,800 | 22 |
| 1 | 8 | 2 | 23 | 344,264 | 28 | 6 | 10 | 15 | 372,832 | 40 |
| 1 | 8 | 4 | 23 | 344,264 | 28 | 7 | 11 | 16 | 614,496 | 77 |
| 8 | 8 | 1 | 30 | 1,606,280 | 175 | 9 | 14 | 21 | 1,376,800 | 172 |
| 8 | 8 | 2 | 30 | 1,606,280 | 175 | 9 | 14 | 21 | 2,556,448 | 319 |
| 8 | 8 | 4 | 30 | 1,606,280 | 175 | 9 | 14 | 21 | 4,915,744 | 613 |

Full 20-row sweep is in `out.exact.txt`.

**The sharpest finding: `P` should be 1 or 2.** Batching the depths is what buys the rounds
(it crosses the 65536-byte threshold into the 2-phase protocol, which sends *half* the wire per
element). Guessing more predecessors buys no extra rounds — the protocol is already 2-phase at
4 rows — and costs bytes and launches linearly. At `P=1` solo the plan is better on all three
axes (6 vs 23 rounds, 200,800 vs 344,264 B, 22 vs 28 launches); at `P=4` eight-session it is
3.06x the wire and 3.5x the launches for the same 9 rounds.

## 6. When 3x is possible, and when it is not

Rounds only; `J` = effective depth, `h` = hit rate, greedy mode with batched agreements:

* **solo**: original `3J-1`, plan `6 + ceil(6(1-h)*3)` for `J>=5`. 3x needs `J >= 7` and, at
  `J=8`, `h >= 0.944`.
* **eight sessions**: original `4J-2`, plan `9 + ceil(6(1-h)*4)` at `J=8`. 3x needs `J = 8`
  (the maximum depth the engine has) and `h >= 0.958`.
* **sampled**: agreements cannot be batched — `step_owner = j % 3` (`dspine2.cpp:2051`) makes
  depth `j`'s token come from a different rank than depth `j-1`'s, so the chain is one hop per
  depth by construction. Original `3J-1`, plan `J+4`; the ratio `(3J-1)/(J+4)` is **1.92x at
  `J=8`** and never reaches 3x at a usable depth.

Three further conditions must hold before any of this becomes time:

    P * bytes_per_row / BW_link   <  rounds_saved * t_round
    extra_launches * t_launch     <  rounds_saved * t_round
    (tail rounds) / (all step rounds)  large enough that a tail-only win is a step win

`t_round`, `BW_link`, `t_launch` are unmeasured here. This is a decision rule, not a result.

## 7. Exposure in the complete critical path

I did not assume a phase fraction. Counting collective call sites in
`dspine2_draft_batch` (`dspine2.cpp:1541-1905`): entry fusion 2, per-stage attention
output reduction 3, MoE reduction 3 (inferred from `dspine2_moe_top3`'s own reduction and its
per-stage use), spine hops 2 x (3 reductions + 1 top-k allgather) = 8, pass-1 candidate
allgather 1. That is **>= 17 rounds before the tail**, against the tail's 23 at `J=8` solo.
The tail is therefore the larger half of the draft step's rounds at full depth, and a smaller
share at lower depth. The verify phase adds more that I did not count. No end-to-end ratio is
claimed.

Against the strongest known qualified alternatives: the original walk is the baseline and is
beaten on rounds at `h` near 1. y03's predecessor-alphabet table is **not** adopted — its T3
falsifier shows the factorized closed form is unsafe at FP32/BF16 and needs the direct path as
a fallback, and this assignment forbids replacing native arithmetic with an approximate
factorization. The plan batches the exact direct path instead.

## 8. Separation of regimes

The plan changes **no** acceptance behaviour: `target_k` is still computed from pass-1
exactly as before, so the verify shape `M(h)`, accepted length, cold prefill and TTFT are
untouched; only the draft step's rounds, bytes and launches move. What differs across regimes
is the achievable hit rate `h`, which is a property of the draft distribution:

* **repetitive editing** — a peaked pass-1 shortlist makes the realized predecessor likely to
  be the top-1 candidate, so `P=1` is the natural setting and `h` should be highest.
* **ordinary prose** — flatter shortlist, lower `h`, `P=2` needed.
* **random / high-temperature outcomes** — sampled mode additionally loses agreement batching,
  capping the round ratio at 1.92x at `J=8` regardless of `h`.
* **task completion / reasoning** — long drafts push `J` toward 8, which is where 3x becomes
  reachable at all; short drafts (`J<=4`) cap at 2.2x.

None of these `h` values is measured. They are the decisive unknown.

## 9. Limitations

* The shim proves the planner, the adoption loop, the collective-order invariants and the
  differential exactness under a structure-preserving emulator. It does **not** prove the
  emulator reproduces the GPU's absolute bits; that needs an isolated HIP build.
* The hit rate `h` is not measured and cannot be measured here. Everything in section 6 is
  conditional on it.
* Reduced shim geometry (H=64, INTER=96, KCAND=8, VOCAB=96); the real 5120/1024 constants are
  used only for the cost model.
* `build_distribution` is implemented to its documented semantics; the hot-set fast path is
  not modelled. Differential results are unaffected.
* `dense_sum` / `block_sum` bodies unread (section 3).
* No device patch was written, so nothing was compiled against HIP or ROCm.
* independent reviewer independent review is mandatory and not mine to grant. Nothing is approved, merged or
  deployed.

[Local workflow details omitted.]

The mechanism needs only: (a) a speculative tail whose step depends on the previous token
through a bounded lookup, (b) a predecessor alphabet known before the walk, (c) an
elementwise rank-ordered collective reduction, and (d) a row-dot GEMM whose per-row reduction
is batch-width independent up to a documented limit. Any MTP/EAGLE-style drafter with a
shortlist-based tail qualifies. The 16-row cap and the 65536-byte mode threshold are specific
to this engine's `launch_prefill` and `bf16_mode`; both must be re-read per target.

## 11. Smallest next implementation

One measurement, no code: instrument the existing v8 tail to record, per depth, whether the
realized predecessor equals the top-1 or top-2 pass-1 candidate of the previous depth. That
single histogram decides whether `P=1` or `P=2` clears `h >= 0.944` and therefore whether
the whole plan is worth a device patch. If it does not clear, the plan is dead and the
remaining lever is the protocol threshold, not the guesses.

## 12. Blockers

* No HIP build permitted, so no device-side batched kernel could be written or validated. The
  batched rows need a row->(slot,depth) remap inside `k_dspine2_tail_step_act`,
  `k_dspine2_tail_rms_align` and the score kernel.
* No real model, so the hit rate and `t_round`/`BW_link`/`t_launch` are unknown.

## 13. Sources read (all under `reference-v8/kernels`)

`runtime/src/dspine2.cpp` (304, 558, 1161, 1541-2082), `runtime/src/runtime_internal.hpp`
(36-142, 144, 591-830, 1789-1800, 2532-2560), `runtime/src/collectives.cpp` (15-16, 122-260,
404-532), `runtime/src/math.cpp` (191-210, 428-470, 674-690), `runtime/src/forward.cpp`
(82-106), `runtime/src/runtime_ops.hip` (4353-4400, 4526-4600, 4856-4930),
`hip/dense.hip` (60-245, 680-710), `hip/wave.hpp` (38-61), `transport/src/reduce3.hpp`,
`transport/src/rdma_fabric.cpp` (1727-1760, 1800-1900, 3608-3780, 3783-4230),
`transport/include/halomesh_transport.h` (60-190, 520-530), `include/halomesh_engine.h`,
`include/halomesh_kernels.h`. Cycle input: `cycle/y03/y03_predtable.cpp`.
