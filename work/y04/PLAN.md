# Y04 PLAN — parallel DSpine2 tail plan (frozen pass-1 predecessor guesses + exact fallback)

Assignment: implement a production-shaped parallel DSpine2 tail plan; inputs are
`reference-v8/kernels` and `cycle/y03/y03_predtable.cpp` only; write only under `work/y04`.
No HIP builds, no network, no external agents, one job on core 10.

## 1. Current path, from source (structure only — nothing here is timed)

`runtime/src/dspine2.cpp:1907-2075` (`dspine2_draft_batch`, tail walk). For each depth
`j = 1 .. eff_max_count-1`, with `bs` live slots, the engine runs:

| step | code | launches | collective |
|---|---|---|---|
| activation | `ops::dspine2_tail_step_act` (`runtime_ops.hip:4353`) | 1 (`bs` blocks) | none |
| sharded down-proj | `linear_bf16_to_f32_cached` -> `hm_bf16_gemm_cached` | 1 (`M=bs`) | `OutputReduction` FP32->BF16, `count=bs*kHidden` |
| residual + RMS align | `ops::dspine2_tail_rms_align` (`runtime_ops.hip:4376`) | 1 | none |
| candidate scoring | `dspine2_cand_score_shard[_compact]` (`runtime_ops.hip:4526/4556`) | 1 | `F32HostReduction`, `n=bs*k_cand` |
| host selection | `dspine2_select_token` (`dspine2.cpp:304`) | 0 | none |
| adoption | `dspine2_agree_error_and_payload` (`dspine2.cpp:558`) | 0 | 1 inline exchange, `<=96 B` |

So the tail is **2 dependent collectives + 1 agreement per depth**, strictly serialized:
depth `j+1` cannot start until depth `j`'s token is agreed. Depth count is
`eff_max_count-1 <= 7` (`kDspine2Block=8`).

## 2. The structural fact that makes a plan possible

The tail step at depth `j` is a pure function of `(slot b, depth j, prev_tok)`:

    act      = SwiGLU( GU_h[b][j-1] + GU_e[prev_tok] )      # GU_h hoisted before the walk
    down     = AllReduce( W_down_shard @ act )               # FP32 sum, BF16 out
    h_corr   = rms_align( x_norm[b*8+j] + tail_scale1*down ) # x_norm fixed before the walk
    scores   = AllReduce( <head[cand], h_corr> )             # 1024 candidates, fixed set

`prev_tok` enters **only** through the `GU_e` row lookup. `x_norm`, `GU_h`, `rms_all`,
and the depth-`j` candidate set are all fixed before the walk starts.

And the predecessor alphabet is known in advance: the token selected at depth `j-1` is
drawn from `dspine2_step_ids_pin`, which is a copy of the pass-1 merged shortlist for
`(b, j-1)` (`dspine2.cpp:1866-1881`). Pass-1 ids and scores are frozen before the walk,
so ranking them is causal — no unobserved target token or distribution is used.

## 3. Work to remove

Compute rows for a small set `G[b][j]` of `P` predecessor guesses per depth, chosen from
the frozen pass-1 shortlist of depth `j-1`, in **one** batched down AllReduce and **one**
batched score reduction for all depths. Then walk the adoption chain:

* hit (`prev_tok in G[b][j]`) -> the already-computed row is adopted, zero collectives;
* miss -> the **exact original single-predecessor path** runs for that depth.

Depth 1 needs no guess: its predecessor is the agreed slot-0 token from pass 1.

## 4. Exactness — the one hard limit

Per-row bits must not move. Verified by reading the kernels:

* `dense_rows<M>` (`hip/dense.hip:88-217`) accumulates `acc[M][4]` with the K loop
  `step = lane; step < k/8; step += 32`, `acc[r][j%4] = fma(w[j],a[j],acc[r][j%4])`,
  `dense_sum(acc[r])`, then a descending XOR butterfly. Row `r`'s arithmetic does not
  depend on `M`. The `M>8` branch (`__shfl_xor` 16,8,4,2,1) and `sum_wave<32>`
  (`hip/wave.hpp:52-61`: 16, 8, 4, then two DPP quad_perms = xor 2, xor 1) are the **same
  tree in the same order**, so `M<=8` and `M>8` agree bit for bit.
* `launch_prefill` (`hip/dense.hip:690`) uses the row-dot path only for `m <= 16`;
  above 16 it switches to `persistent_prefill` (WMMA tiles) — a different kernel.
  **Therefore the batch width is capped at 16 rows per down-proj launch.**
* `dspine2_cand_dot` reduces per `(row, candidate)` wave with `sum_wave(dense_sum(...))`;
  independent of launch geometry.
* `k_dspine2_tail_rms_align` / `k_dspine2_tail_step_act` are per-row blocks with fixed
  intra-block trees.
* The collective reduction is elementwise `rank_add(rank_add(p0,p1),p2)` in rank order
  (`transport/src/reduce3.hpp`), identical in the scalar and AVX-512 paths and identical
  in the one-round and two-round protocols. `reduce_span` orders `p[]` by rank id in both
  (`rdma_fabric.cpp:3825-3851` vs `4100-4230`). **So crossing the 65536-byte mode
  threshold does not move any element's bits.**

Consequence: a row computed inside a batch of width `W <= 16` is bit-identical to the same
row computed alone. The plan is exact, not approximate. No factorization, no re-quantization,
no change to activation, BF16 rounding, lane order, candidate order, RNG or stopping.

Residual risk, stated not hidden: `dense_sum` and `block_sum` bodies were not read; the
argument only needs them to be `M`-independent, which the launch structure implies.

## 5. Cost model and the falsifiable 3x condition

Real geometry: `kHidden=5120`, `k_cand=1024`, `kPrefillModeBytes=65536`,
`HM_RDMA_INLINE_MAX_BYTES=96`. Per row: down payload `5120*4=20480 B`, score payload
`1024*4=4096 B`. Mode thresholds (`runtime_internal.hpp:144`, `collectives.cpp:16,510`):
down is one-round below 65536 B (wire `2x` payload per rank) and RS+AG at or above
(2 phases, wire `~1x`); score is one-round below and two-round at or above.

Plan rounds (0 misses) = 2 phases (down) + 1-2 (score) + agreements. Agreements cannot be
batched in sampled mode: `step_owner = j % 3` (`dspine2.cpp:2051`) makes depth `j`'s token
come from a different rank than depth `j-1`'s, so the chain is inherently one hop per depth.
Greedy mode has `step_owner = 0`, so its agreements can be batched into
`ceil((4+4*bs*(J-1))/96)` exchanges.

Falsifiable 3x conditions (counts, not speed):

* **greedy**: `3(J-1)` rounds -> `<= 4 + ceil(...)`. 3x needs `J >= 3` at `bs=1`.
* **sampled**: `3(J-1)+2` -> `(J-1) + 5`. The ratio is `(3J-1)/(J+4)`, which is
  **1.92x at `J=8`** and only approaches 3x asymptotically — **3x on rounds is unreachable
  in sampled mode at any depth the engine actually uses**.
  (Corrected after implementation: the first draft of this line omitted the two fixed
  exchanges on both sides and quoted 2.33x at `J=8`. The measured model gives 23 -> 12.)
* Any real win also needs `P * bytes_per_row / BW_link < rounds_saved * t_round` and
  `extra_launches * t_launch < rounds_saved * t_round`. `t_round`, `BW_link`, `t_launch`
  are unmeasured here, so this stays a decision rule, not a result.

## 6. Minimal disproof

A plan that adopts a row without checking `prev_tok in G[b][j]`, or that batches wider than
16 rows, must fail a bitwise comparison of `h_corr` and scores against the original walk.
Both are built in as selectable negative controls. A mode-crossing control (same rows split
into a sub-65536 and a super-65536 collective) must pass, which is what makes batching legal.

## 7. Not doing

No device-side patch: the batched rows need a row->(slot,depth) remap inside
`k_dspine2_tail_step_act`, `k_dspine2_tail_rms_align` and the score kernel, which is new
HIP code that cannot be compiled or run under this assignment's constraints. So the
deliverable is the real host planning/adoption loop plus a selectable deterministic native
shim and an exact wire schedule. No claim of real performance.

## 8. Implementation shape

`y04_tail_plan.cpp`: constants with provenance; BF16 RNE; a `wave_dot` that reproduces the
4-accumulator + 32-lane XOR-butterfly reduction; the tail step with 3 rank shards reduced
through the transport's `rank_add` order; a 3-rank fabric shim that logs every collective
with its real-geometry mode, phases and per-rank wire bytes and asserts identical collective
order across ranks; a slot-lifetime ledger; the original walk and the plan walk; bitwise
comparison; adversarial cases; negative controls; a cost sweep.

## 9. Independent validation

independent reviewer review remains mandatory and is not mine to grant. The shim proves the planning and
adoption logic and the differential exactness under a structure-preserving emulator. It
does **not** prove the emulator reproduces the GPU's absolute bits; that needs an isolated
HIP build, which is out of scope here.

## 10. Retention and fallback

The planner is deterministic and identical on all ranks. If the cost model says the plan
does not pay (width capped at 16, ragged depths, or `P=1`), it emits the original walk
unchanged. A miss costs exactly the original path for that depth and nothing more.
