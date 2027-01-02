# y15 — GREEDY DSpine2 tail: owner-only shortlist gather

Scope: one isolated, production-shaped patch under `work/y15`. No source edits outside
`work/y15`. No HIP/Cargo build, no services, no network, no devices, no child agents.
Inputs read: `../reference-v8/kernels` and `review/cycle/y08` (context only), plus the three
cycle markdown files and the mandated skills.

## 1. Current full path and cost (measured from source, not assumed)

Greedy DSpine2 tail, `runtime/src/dspine2.cpp:1988-2079`, per speculative step
`j = 1 .. eff_max_count-1` (`eff_max_count <= kDspine2Block = 8`):

| # | Stage | Call site | Collective |
|---|---|---|---|
| 1 | tail step activation | `ops::dspine2_tail_step_act` :1994 | none |
| 2 | column-sharded `tail_down_proj` | `OutputReduction` :2000-2011 | 1 FP32 allreduce, `bs*kHidden` |
| 3 | residual + exact FP32 RMS align | `ops::dspine2_tail_rms_align` :2014 | none |
| 4 | **score locally owned Top-1024** | `F32HostReduction` :2019-2026 | **1 allreduce of `bs*k_cand` FP32** |
| 5 | greedy decision | `dspine2_select_token` :2037 | none (host) |
| 6 | owner decision + error agreement | `dspine2_agree_error_and_payload` :2064 | 1 inline exchange, <=96 B |

Stage 4 is the only stage whose payload is *vocabulary-shaped* rather than
*activation-shaped*, and it is the only one that is redundant for greedy:

* `k_dspine2_cand_score_shard` (`runtime_ops.hip:4526-4551`) writes, per candidate position,
  `-INFINITY` when `id >= kVocab`, `0.f` when the id is **not** in this rank's head shard, and
  the dot product when it is. `k_dspine2_cand_score_shard_compact` (:4556) plus the host
  `memset`/`-INFINITY` prefill at `dspine2.cpp:2004-2013` produce the identical local vector.
* Therefore **at every position exactly one rank contributes a non-`+0.0f` value**, and the
  stock `reduce3` sum `((L0+L1)+L2)` (`transport/src/reduce3.hpp:20-39`,
  `halomesh_transport.h:255` `hm_rdma_reduce3_fp32`) is a *sum of one value and two zeros*.
* Greedy needs only `argmax` over those positions (`dspine2_select_token` :329-345) plus, when
  `min_cum_prob > 0`, a local `exp` denominator over the same positions (:336-343). Neither
  needs a distributed sum, and neither needs the value on ranks 1/2: the owner is rank 0
  (`step_owner = greedy ? 0u : j % 3`, :2062).

Cost of stage 4 as shipped, from the transport source:

* `F32HostReduction::begin` (`collectives.cpp:504-512`) picks
  `TWO_ROUND_FP32` when `n*4 >= kPrefillModeBytes` (65536), else `ONE_ROUND_FP32`.
  With `k_cand = kDspine2Pass1TopK = 1024`: `bs <= 8` -> one-round, `bs = 16` -> two-round.
* one-round (`rdma_fabric.cpp:3864-3925`): every rank writes its **whole** vector to **both**
  peers. Per-rank TX = `2*pad*4`, 1 phase.
* two-round (`rdma_fabric.cpp:3927-4130`, `hm_rdma_shard_bounds` :1727): phase 1 sends this
  rank's third to both peers, phase 2 sends the reduced third to both peers.
  Per-rank TX ~= `4*pad*4/3`, **2 phases**.
* `pad = (bs*k_cand + 31) & ~31` (`collectives.cpp:507`). Stock sizes the payload from `bs`,
  **not** from the slots that are still active at step `j` — a ragged batch pays full price for
  slots that `dspine2_select_token` never reads (:2033 `if (j >= target_k[b] || !(ran_mask & (1u<<b))) continue;`).

## 2. Work to remove

Replace stage 4's `bs*k_cand` allreduce, **for greedy only**, with a one-round byte-slice
gather of *only the positions this rank actually owns*, packed in original
(slot-major, candidate-minor) shortlist order, delivered to rank 0, which then reconstructs the
stock vector bit-for-bit and calls the **existing** `dspine2_select_token`. The native sharded
head kernel is untouched; no replica, no distributed `exp`, no re-quantisation, no new sampler.

Kept as-is: stages 1,2,3,5,6. Kept as-is: the entire sampled path. Kept as-is: Pass-1
(`dspine2_allgather_topk`) and slot 0.

## 3. Assumptions (each one is a falsifiable claim)

A1. `e.w.head_off/head_rows` are per-rank shard bounds loaded from the model index
    (`loader.cpp:1741-1742`), so **no rank can compute another rank's bounds**. Any
    rank-dependent-sized payload therefore needs the bounds exchanged once. *Disproved below.*
A2. Every candidate position is owned by at most one rank **iff** the three head ranges are
    pairwise disjoint. If they overlap, stock sums two contributions and the gather cannot.
A3. All ranks hold byte-identical `dspine2_step_ids_pin` (`dspine2_allgather_topk` is an
    allgather, :1790) and identical `ran_mask`/`target_k` (both adopted from the owner,
    :1868-1878 and :2069-2077). So per-step counts are a pure function of replicated state and
    need no extra agreement. *Cross-checked per step anyway, see 6.*
A4. `e.dspine2_step_scores_pin` lives in the `hipHostMalloc(..., hipHostMallocCoherent)` slab
    (`dspine2.cpp:927-947`), so the head kernel may write it and the host may read it after
    `sync_producer`. This replaces the RDMA slot buffer as the kernel destination.
A5. `hm_rdma_allgather_bytes` (`halomesh_transport.h:510`, `rdma_fabric.cpp:4662`) is a
    sound carrier: one round, per-rank disjoint slices, `memcpy`s `local_src` into its own
    registered tx slot (`rdma_fabric.cpp:4808-4814`), refuses while a collective is in flight
    (:4743), and fails fatal on a short peer slice (`rs.data_bytes != rank_bytes[peer]`, :4889).
A6. `rank_add` operand order is pinned in both the scalar and the AVX-512 reducer
    (`reduce3.hpp:20-22`, :62-66), so `((L0+L1)+L2)` is reproducible on the host from one
    value and two `+0.0f`.

## 4. Conditional end-to-end opportunity

Per tail step, per rank, with `A(j)` = number of *valid, in-any-shard* positions among the
slots still active at step `j`, and `own_r(j)` the part owned by rank `r`:

* stock per-rank TX = `2*pad*4` (one-round) or `4*pad*4/3` (two-round), `pad = bs*k_cand`.
* new per-rank TX = `2*own_r*4`, always **1 phase**.

Uniform-id expectation `own_r ~= A/3`, so `~3x` fewer bytes at `bs <= 8` and `~2x` fewer
bytes plus one fewer phase at `bs = 16`. For a ragged batch the ratio grows without bound as
slots retire, because stock's payload does not shrink with `ran_mask` and the new one does.
`>= 3x` on the stage-4 bytes holds iff `A(j) <= pad` and the shard split is balanced; the
exact per-shape numbers are in `REPORT.md`.

## 5. Counterargument (stated before measuring)

* The win is **wire bytes and phases**, not measured time. The new path adds two host memcpys
  per rank per step (own slice into the tx slot, peer slices into `full_dst`,
  `rdma_fabric.cpp:4814` and :4895) that the one-round allreduce does not pay, because there
  the kernel writes the registered buffer directly. On a link-bound step that is a clear win; on
  a memcpy-bound step it is not. Timing is unknown and no claim is made.
* `hm_rdma_allgather_bytes` delivers every slice to **every** rank. Ranks 1 and 2 receive bytes
  they never read: `2*sum(own)` total instead of `2*(own_1+own_2)` for a true root gather.
  There is no root-gather primitive in the public API, so this 1.5x is the price of reusing
  existing transport. Quantified in `REPORT.md`; it is the single biggest remaining lever.
* Moving the head kernel's destination from the registered slot buffer to the pinned coherent
  slab is an unmeasured device-side change (A4).
* The gather path costs one extra inline exchange on the first greedy tail of an engine
  (bounds + capability vote), cached afterwards.

## 6. Exactness, malformed input, fallback

* **Signed zeros / NaN / +-inf**: rank 0 rebuilds each owned position with the *same* pinned
  expression `rank_add(rank_add(a,b),c)` where `a,b,c` are `v` at the owner and `+0.0f`
  elsewhere. So `-0.0f` becomes `+0.0f`, an sNaN becomes the quieted NaN with payload and
  sign preserved, and `+-inf` survives — bit-identical to `hm_rdma_reduce3_fp32`.
  `id >= kVocab` fills `-INFINITY`; valid-but-unowned fills `+0.0f`; both match stock.
  Non-finite owned values are **carried, not rejected**: `dspine2_cand_score_shard` only
  returns `hipGetLastError()` (`runtime_ops.hip:4903`) and never reads the device reject flag,
  so a non-finite dot reaches the host today and `dspine2_select_token` skips it
  (`dspine2.cpp:331`). Rejecting it would change observable behaviour.
* **Malformed structure** fails fast, never silently: bad `bs`/`k_cand`, non-disjoint or
  out-of-range head bounds, a pack count that disagrees with the plan, a per-step count
  cross-check mismatch, a short peer slice, a stale slot, a broken peer-link map.
* **Transport buffers and status**: the adapter retires the slot the next collective will use
  before posting (no overlap with an occupied slot), refuses while a collective is in flight,
  and maps every transport status through the existing `map_t_at` to `HM_ENGINE_E_RDMA`.
* **Partial packets**: `exchange_byte_slices` compares `rs.data_bytes` with the expected
  `rank_bytes[peer]` and latches `HM_TRANSPORT_E_RDMA_TAG_MISMATCH`; the adapter propagates it
  and additionally re-derives the layout from replicated state, so a truncated slice can never
  be mistaken for a shorter plan.
* **Fallback before a run starts**: `use_gather` is decided once, before the tail loop, from
  replicated data plus a once-per-engine agreed capability vote, and is never re-decided per
  step. When it is false the code path is byte-identical to stock.
* **Mixed slots**: only positions of slots with `j < target_k[b]` and `ran_mask` bit set are
  packed. Inactive rows are not transferred because stock never reads them.
* **Sampled path**: gated off entirely; `!greedy` executes the stock statements unchanged.

## 7. Minimal disproof

D1. `hm_rdma_allgather_bytes` requires *identical* `rank_offsets`/`rank_bytes` on all ranks
    (`halomesh_transport.h:510-519`) and the runtime has no replicated source for head bounds
    (A1). Executable: two ranks deriving their own table from local state only, on a shard
    layout where the tables differ, and the resulting gathered buffer silently mis-assigns
    values while every local API check passes.
D2. The inline control path cannot carry the payload: `HM_RDMA_INLINE_MAX_BYTES = 96`
    (`halomesh_transport.h:73`) versus `~5.5 KiB` of owned FP32 at `bs=16`.
D3. The stock allreduce cannot be narrowed: it is a sum over a dense `bs*k_cand` vector, so
    "only owned positions" is not expressible without changing the collective type.

## 8. Independent validation

CPU-only, `g++ -O2 -std=c++20 -fno-fast-math -ffp-contract=off`, one job, `taskset -c 6`,
`ulimit -v` 800 MiB. The harness compiles the **verbatim** new production header, the
**verbatim** `dspine2_select_token` from `dspine2.cpp`, and the **verbatim** `rank_add` /
`scalar_reduce` from `reduce3.hpp`, extracted by `tools/extract_v8.py` with per-function
sha256 in a manifest, against a CPU shim of the transport. Negative controls must fail; a
control that passes is a defect in the test, not a pass.

## 9. Future isolated hardware protocol

Compare, on one node with a loopback fabric, stage-4 wall time and bytes for
(a) stock `F32HostReduction`, (b) this gather, (c) a root-gather primitive, at
`bs = 1,2,4,8,16` and at a ragged `ran_mask`; and A/B the head kernel destination
(registered slot buffer vs pinned coherent slab). That is the smallest step that discriminates
the two counterarguments in section 5.

## 10. Retention and fallback experiment

Keep the patch only if (a) the differential is bit-exact on every active row and every greedy
decision over the full randomised sweep including the crafted signed-zero/NaN/inf/tie cases,
(b) every negative control fails, (c) the accounting shows a byte and phase reduction at every
`bs` in {1,2,4,8,16} with no shape worse than stock, and (d) a hardware run shows no stage-4
regression. Otherwise revert to stock and record the reason.
