# PLAN.md — y06: owner-side exact greedy tail for DSpine2

Scope: research + isolated host prototype only. No engine edits, no HIP, no Cargo, no
[Local workflow details omitted.]
one job, <=450 MiB RAM, <=100 MiB scratch.

## 1. Current full path (source-bound)

Target: `runtime/src/dspine2.cpp::dspine2_draft_batch`, Pillar 3, the 7-step
single-vocab E tail (source alias `../reference-v8/kernels`, read-only).

Pass-1 ends with, replicated on all three ranks:
- `e.x_norm` = h_base `[bs, 8, 5120]` BF16 (dspine2.cpp:1739-1745),
- `e.dspine2_tail_rms` (per-row RMS, dspine2.cpp:1771),
- `e.dspine2_tail_gh/uh` (hoisted GU_h, computed *before* the pass-1 allgather,
  dspine2.cpp:1768-1786),
- `dspine2_merged_ids_pin/vals_pin` = merged pass-1 Top-1024 (dspine2.cpp:1790-1793),
- slot-0 token agreed by inline exchange with `owner_rank = 0` (dspine2.cpp:1867-1869).

Then per depth j = 1..eff_max_count-1 (dspine2.cpp:1968-2080), **serial, all ranks**:
1. `dspine2_tail_step_act` — local act shard `[bs, local_inter]` (E-cache row of
   prev token + hoisted GU_h, SwiGLU), pure rank-local (runtime_ops.hip:4353-4374).
2. `linear_bf16_to_f32_cached(tail_down_proj)` + `OutputReduction` — **collective A**
   (dspine2.cpp:1978-1989, `begin` at :1981). count = `bs * kHidden`, sized by bs,
   *not* by active slots.
3. `dspine2_tail_rms_align` — h_corr `[bs, 5120]` BF16 (runtime_ops.hip:4376-4395).
4. `dspine2_cand_score_shard_compact` + `F32HostReduction` — **collective B**
   (dspine2.cpp:1996-2028, `begin` at :1998). count = `bs * k_cand`, sized by bs,
   *not* by active slots.
5. `dspine2_select_token` on host, greedy = max score then lowest id
   (dspine2.cpp:329-346).
6. `dspine2_agree_error_and_payload(..., owner_rank = 0)` — **collective C**, inline
   <=96 B (dspine2.cpp:2063-2066).

Cost per depth, from `bf16_mode()` (runtime_internal.hpp:137-142) and
`F32HostReduction::begin` (collectives.cpp:504-512):

| bs | A mode | A rounds | B mode | B rounds | C rounds | bytes sent/rank/depth |
|----|--------|----------|--------|----------|----------|----------------------|
| 1  | ONE_ROUND_FP32_TO_BF16 | 1 | ONE_ROUND_FP32 | 1 | 1 | 40,960 + 8,192 + 144 |
| 8  | PREFILL_RS_BF16_AG     | 2 | ONE_ROUND_FP32 | 1 | 1 | 163,840 + 65,536 + 144 |
| 16 | PREFILL_RS_BF16_AG     | 2 | TWO_ROUND_FP32 | 2 | 1 | 327,680 + 87,381 + 144 |

One-round modes post the full payload to **both** peers and reduce locally
(rdma_fabric.cpp:3855-3905); two-round modes are RS+AG and send one payload total.
A flips to two rounds at bs >= 4, B at bs = 16.

## 2. Work to remove

The three shards' reductions are the only reason collectives A and B exist. Both are
*element-wise 3-way sums in rank order* — `rank_add(rank_add(a,b),c)` in FP32 with
first-NaN priority, then BF16 RNE for A (reduce3.hpp:27-35, 53-56, 76-90).

Candidate: run the greedy tail at one request owner, materialise the three native
shard arrays locally, apply **the same** reduce3, and broadcast IDs + status once.
Variants, all exact, all greedy-only:

- **V1 (minimal, preferred):** owner holds read-only replicas of the peers' head
  shards. Collective B disappears; C becomes owner-authoritative (it already is).
  A unchanged. No new transport primitive. +841.5 MiB at rank 0.
- **V1b:** V1 plus the owner also reproduces A from the peers' act shards
  (`[bs, local_inter]` BF16, 3,392 B/slot) with a down_proj replica. A becomes an
  allgather of 6x smaller payload. +874.7 MiB, 2/3 more down-GEMM at the owner.
- **V2:** full tail replica (E-cache + head + GU_h + down). Zero per-depth rounds.
  +2.55 GiB, all three shards' GEMM work serialised on the owner.

## 3. Assumptions

1. Device determinism: the same shard-shaped kernel, same shapes, same input bits,
   on the same gfx1151 part, yields the same bits on a different node. This is the
   **only** unproved assumption and it is the hardware gate. No GEMM width changes.
2. Replica bytes equal the owner's shard bytes (digest-agreed at load).
3. The dot is a pure function of (shard-local column, h_corr row, lane map), so the
   score does not depend on the entry batch composition (runtime_ops.hip:4466-4550:
   one wave per entry, `q = lane & 3`, fixed stride over `kHidden/8` groups).
4. Round latency L and effective bandwidth B are **unmeasured** here; every payoff
   number stays symbolic in L and B.

## 4. Conditional end-to-end opportunity, and the counterargument

Opportunity: V1 removes 7 rounds and 16.9% of the tail bytes per draft batch at
bs=1 (7 rounds, 28.6% at bs=8; 14 rounds, 21.1% at bs=16). V2 removes 20-27 rounds
and ~100% of the bytes.

Counterargument (mine, and I think it wins): the tail is one serial phase of one
draft batch. At an archived 39.37 tok/s solo the whole step is ~25 ms/token; 21
rounds only matter if L is milliseconds. At L = 10 us V1 saves ~70 us per draft
batch, i.e. ~0.1-0.3% of a step. **This is not a 3x lever.** I will report the
breakeven L* and the loss cases rather than sell the mechanism.

Falsifiable 3x condition: the tail's collectives would have to be >=2/3 of the step,
i.e. L >= ~2 ms/round at bs=1. Nothing in the source or the archived client numbers
supports that. If someone measures L that high, V1/V2 become large wins and this
plan's conclusion flips.

## 5. Minimal disproof

Host prototype that (a) reproduces `rank_add`/`reduce3`/BF16-RNE/greedy-select
bit-for-bit from the source, (b) runs the native 3-round-per-depth distributed loop
and the owner loop on identical state and requires bit-identical outputs, and
(c) has a mutation for every claim so each test is proven to catch its bug class.
If the owner loop cannot be made bit-identical, the design is dead and I say so.

## 6. Exactness

- Same kernel, same shape, same shard bytes; the owner calls the shard-shaped kernel
  three times (one per shard), never a fused wider GEMM.
- The owner materialises the three native shard arrays and calls the *same* reduce3
  in rank order, so -0.0 -> +0.0, NaN payload priority and BF16 RNE all come from
  the same code path. A "just take the one non-zero" shortcut is a *tested mutation*.
- Selection is order-independent by construction (max score, then lowest id), so the
  owner may score in any batch order; sampled mode is *not* touched.

## 7. Independent validation

A blind reviewer re-derives the round/byte table from the source, re-runs the
prototype with a different seed, and writes their own mutation. I do not self-approve.

## 8. Future isolated hardware protocol (not built here)

On a dev machine with one gfx1151: (i) run the scoring kernel twice for the same
(shard, h_corr) inside different entry batches and require identical bits;
(ii) run it on two different nodes for the same bytes and require identical bits;
(iii) time one round of A at bs=1 and bs=8 to pin L. Only then does V1b/V2 get a
speed claim. No cluster push without the mandatory pre-deploy gate.

## 9. Retention and fallback

Mode is chosen at load, agreed across ranks with a digest, and never switched at
runtime. Sampled batches and any precondition failure use the native path
explicitly; a missing or mismatched replica is a hard error, never a silent
fallback. Retention experiment: keep V1 only if the measured round saving exceeds
the cost of 841.5 MiB of KV/prefix headroom on the same node.
