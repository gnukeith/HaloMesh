# REPORT.md — y06: owner-side exact greedy tail for DSpine2

Preliminary research only. Nothing is merged, approved or deployed. No cluster
[Local workflow details omitted.]
`work/y06/` of this worktree. Independent review (including independent reviewer) is still
mandatory and I do not self-approve.

## 1. Verdict

An exact owner-side greedy tail is **possible and provably bit-identical on
host**, but it is **not a 3x lever and I do not recommend building it for
speed**.

- The candidate is safe: same weights, same precision, same shard-shaped
  kernels, same reduce3 in the same rank order, greedy path only, no extra
  speculation, no new transport primitive.
- The payoff is small in absolute terms: at a plausible 10 µs round it removes
  7 of 21 rounds and ~63 µs per draft batch at bs=1, i.e. a fraction of a
  percent of a decode step.
- The aggressive variants **lose** at bs=8 unless the round latency is
  25-30 µs or more, because they serialise three shards' GEMM work on one GPU.
- The one thing that would change the verdict is an unmeasured number: the
  per-round latency of this fabric at 20 KB payloads. If it is milliseconds
  rather than microseconds, the tail's collectives dominate and every variant
  here becomes a large win.

So the deliverable is: the exactness machinery, proven with discriminating
mutation tests, plus a falsifiable cost model that says when it wins and when
it loses. The speed claim is deliberately left open.

## 2. What the source actually does (the readout)

`runtime/src/dspine2.cpp::dspine2_draft_batch`, Pillar 3, lines 1968-2080.
After pass-1 every rank holds the same h_base, tail_rms, hoisted GU_h, merged
pass-1 Top-1024 and the agreed slot-0 token. Then for each depth j:

| step | what | collective |
|---|---|---|
| 1 | `dspine2_tail_step_act` — act shard `[bs, local_inter]`, rank-local | none |
| 2 | `linear_bf16_to_f32_cached(tail_down_proj)` + `OutputReduction` | **A**, `bs*5120` FP32 |
| 3 | `dspine2_tail_rms_align` — h_corr | none |
| 4 | `dspine2_cand_score_shard_compact` + `F32HostReduction` | **B**, `bs*1024` FP32 |
| 5 | `dspine2_select_token` on host, max score then lowest id | none |
| 6 | `dspine2_agree_error_and_payload(..., owner_rank=0)` | **C**, 72 B inline |

Both A and B are sized by **bs** (dspine2.cpp:1981 and :1998), not by the number
of slots still active, so a ragged batch pays full price at every depth. Only the GPU-side scoring is
ragged aware, because the compact candidate list filters on `j < target_k[b]`
(dspine2.cpp:1940). The prototype confirms both halves: for
`target_k = {8,8,8,8,4,4,2,1}` the shipped rounds and bytes are identical to a
uniform batch (28 rounds, 1,606,647 B/rank) while the scored candidate count
drops from 7,188 to 3,731.

Both reductions are the same three-shard FP32 sum in **rank order**:
`rank_add(rank_add(a,b),c)` with first-NaN priority, then BF16 RNE for A
(`transport/src/reduce3.hpp:27-35`, `rdma_fabric.cpp:3862-3888` indexes `p[]`
by peer id, never by link order). B sums three arrays in which each candidate
position is non-zero on exactly one rank and invalid ids are `-INFINITY` on
all three, so B is a full-width sum of mostly zeros.

**The Tencent reference is different in kind, and the difference matters.**
`sglang_dspine/models/deepseek_v4_dspine2.py:1517-1566` calls
`execute_fused_dsv4_tail_walk` with `full_embed_weight` and
`full_lm_head_weight` (both gathered to every rank, lines 895-918) and
`rep_w_fp8` — a **replicated row-FP8 head**. So the coordinator's claim is
confirmed: it is a fused, sequential, replicated-weight tail. Two of its three
properties are not available to us: replicating the full vocabulary at every
rank is 2.65 GB per rank, and the fast head path is FP8, which HaloMesh's
native-weights rule forbids. What *is* transferable is the idea that the tail
should not need a collective per depth.

## 3. The design

Run the greedy tail at one request owner, materialise the three native shard
arrays locally, apply **the same** reduce3 in the same rank order, and ship
only the selected ids and the status. Three variants, all greedy-only:

- **V1 (minimal, the candidate):** the owner holds read-only replicas of the
  peers' head shards and scores all three shards itself. Collective B
  disappears. A and C are untouched. No new transport primitive.
- **V1b:** V1 plus the owner reproduces A from the peers' act shards
  (`[bs, local_inter]` BF16, 3,392 B/slot) using a `tail_down_proj` replica,
  so A becomes an allgather of a 6x smaller payload.
- **V2:** full tail replica (E-cache + head + GU_h + down). Nothing crosses
  the wire per depth; one broadcast at the end.

Exactness rests on four facts, all checked in the prototype:

1. The owner never changes a GEMM width. It calls the *shard-shaped* kernel
   three times, once per shard, with that shard's bytes. No fused wider GEMM.
2. The per-candidate dot is a pure function of (shard-local column, h_corr
   row, lane map): `dspine2_cand_dot` gives one wave per entry with
   `q = lane & 3` and a fixed stride over `kHidden/8` groups
   (`runtime_ops.hip:4466-4550`), so the score does not depend on how many
   other entries are in the launch.
3. The owner materialises A0/A1/A2 exactly as each rank would and calls the
   same reduce3, so `-0.0 -> +0.0`, NaN payload priority and BF16 RNE all come
   from the same code path. The tempting shortcut "only one shard is non-zero,
   take it" is a **tested mutation** and it does change bits.
4. Selection is order-independent by construction (max score, then lowest
   id), so the owner may score in any batch order.

The one assumption I cannot prove on host is **device determinism**: the same
kernel, same shapes, same input bits, on a different gfx1151 node. That is the
hardware gate, and it is stated as a gate, not as a result.

## 4. State availability, memory and load burden

| item | rank 0 today | V1 adds | V1b adds | V2 adds |
|---|---|---|---|---|
| head shard | 441,384,960 B | +882,442,240 B | +882,442,240 B | +882,442,240 B |
| `tail_down_proj` shard | 17,694,720 B | — | +34,734,080 B | +34,734,080 B |
| `tail_gu_e_cache` shard | 893,583,360 B | — | — | +1,754,071,040 B |
| `tail_gu_h` + E-side shards | 70,778,880 B | — | — | +138,936,320 B |
| **extra resident at rank 0** | — | **841.6 MiB** | **874.7 MiB** | **2,680.0 MiB** |
| one-time load gather | — | 882,442,240 B | 917,176,320 B | 2,810,183,680 B |

`dspine2_init_caches` already requires `cache_need + 256 MiB` free
(dspine2.cpp:906-909). For rank 0 `cache_need` is 1,076,428,800 B, so V1
raises the free-memory precondition from ~1.28 GiB to ~2.13 GiB. That is the
real cost of V1 and it competes directly with KV and prefix headroom on a
unified-memory node. Peak RSS is unmeasured in the ledger, so I am quoting
incremental bytes, not a footprint.

The load gather is one `allgather_columns`-style transfer of the same bytes,
digest-agreed across ranks before the tail is enabled. An alternative is to
have the shard tool write the full head into rank 0's file, which avoids the
transfer but duplicates 882 MB on NVMe and changes the sharding contract.

## 5. Rounds and wire bytes

Uniform full-depth greedy batch, 7 depths, production geometry
(`hidden 5120, vocab 129280, tail_inter 5120, k_cand 1024`):

| bs | variant | rounds | sent/rank 0 | sent/rank 1 | critical GFLOP |
|---|---|---|---|---|---|
| 1 | baseline | 21 | 345,072 | 345,072 | 0.148 |
| 1 | V1 | 14 | 287,728 | 287,728 | 0.197 |
| 1 | V1b | 14 | 49,392 | 48,496 | 0.440 |
| 1 | V2 | 1 | 88 | 0 | 0.440 |
| 8 | baseline | 28 | 1,606,647 | 1,606,647 | 1.186 |
| 8 | V1 | 21 | 1,147,895 | 1,147,895 | 1.578 |
| 8 | V1b | 14 | 388,080 | 380,912 | 3.523 |
| 8 | V2 | 1 | 592 | 0 | 3.523 |
| 16 | baseline | 35 | 2,906,449 | 2,906,449 | 2.373 |
| 16 | V1 | 21 | 2,294,775 | 2,294,775 | 3.156 |
| 16 | V1b | 14 | 775,152 | 760,816 | 7.046 |
| 16 | V2 | 1 | 1,168 | 0 | 7.046 |

The round counts come from the real mode table: A is one round while
`bs*5120*4 < 65536` (bs <= 3) and two rounds above; B is one round while
`bs*1024*4 < 65536` (bs <= 15) and two rounds at bs=16. V1 therefore removes
7 rounds at bs=1, 7 at bs=8 and **14** at bs=16, because at bs=16 B itself is a
two-round protocol.

Ragged 8 sessions, `target_k = 8,8,8,8,4,4,2,1` (35 of 56 uniform
slot-depths):

| variant | rounds | sent/rank 0 |
|---|---|---|
| baseline as shipped (bs-sized) | 28 | 1,606,647 |
| baseline ragged-aware (**not built**) | 28 | 1,004,533 |
| V1 head replica (bs-sized) | 21 | 1,147,895 |
| V1 ragged-aware (**not built**) | 21 | 717,813 |
| V1b act allgather ragged-aware | 14 | 242,928 |
| V2 full replica | 1 | 592 |

Honesty note: **part of the apparent owner win is available to the baseline
for free.** Sizing the two collectives by the active slot count, which needs
only a row-compaction step and no owner at all, cuts the baseline's bytes by
37% at the same 28 rounds. The owner design's distinctive contribution is the
*round* reduction, not the byte reduction. V1 beats the ragged-aware baseline
on rounds (21 vs 28) but is worse on bytes (1,147,895 vs 1,004,533), so the
two are complementary and the honest best is V1 **plus** ragged-aware sizing.

## 6. Breakeven, and when it loses

Candidate wins when `(rounds saved)*L + (bytes saved)/W >= (extra FLOPs)/F`.
L (round latency), W (link bytes/s) and F (effective BF16 GEMM rate at these
shapes) are **all unmeasured here**; the grid below is assumptions, not
results.

Breakeven L* in microseconds (columns: F = 1/5/10 TFLOP/s, W = 10/25 GB/s):

| bs | variant | F=1TF,W=10G | F=1TF,W=25G | F=5TF,W=10G | F=5TF,W=25G | F=10TF,W=10G | F=10TF,W=25G |
|---|---|---|---|---|---|---|---|
| 1 | V1 | 6.17 | 6.67 | 0.58 | 1.07 | -0.12 | 0.37 |
| 1 | V1b | 37.50 | 40.04 | 4.12 | 6.66 | -0.05 | 2.48 |
| 1 | V2 | 12.88 | 13.91 | 1.20 | 2.23 | -0.26 | 0.77 |
| 8 | V1 | 49.40 | 53.33 | 4.64 | 8.57 | -0.96 | 2.97 |
| 8 | V1b | 158.21 | 163.43 | 24.68 | 29.90 | 7.99 | 13.21 |
| 8 | V2 | 80.60 | 84.17 | 11.36 | 14.93 | 2.71 | 6.28 |

A negative L* means the candidate wins at any latency. Saving per draft batch
in microseconds at F=5 TFLOP/s, W=25 GB/s:

| bs | L | V1 | V1b | V2 |
|---|---|---|---|---|
| 1 | 5 µs | +27.5 | **-11.6** | +55.4 |
| 1 | 10 µs | +62.5 | +23.4 | +155.4 |
| 1 | 50 µs | +342.5 | +303.4 | +955.4 |
| 8 | 5 µs | **-25.0** | **-348.6** | **-268.1** |
| 8 | 10 µs | +10.0 | **-278.6** | **-133.1** |
| 8 | 50 µs | +290.0 | +281.4 | +946.9 |

**When it loses, explicitly:**

1. **V1b and V2 at bs=8 with L below ~25-30 µs.** They move all three shards'
   down-GEMM work onto one GPU. That is 2/3 more critical-path FLOPs than the
   baseline's per-rank share, and at 5 TFLOP/s it costs more than 7-14 rounds
   save. The aggressive variants are only safe if the APU sustains a high
   effective rate on a `[8, 1696] x [1696, 5120]` BF16 GEMM, which is a small-M
   shape and is exactly where a WMMA kernel can be far below peak.
2. **V1 at bs=8 with L below ~4.6 µs** (at 5 TFLOP/s), or below ~49 µs if the
   effective rate is only 1 TFLOP/s. V1's extra work is only the tripled
   scoring, so it is the robust one, but it is not unconditionally free.
3. **Memory-tight nodes.** 841.6 MiB at rank 0 is 1-3% of a large KV budget
   and could push a node under the `cache_need + 256 MiB` precondition. That
   is a real loss, not a rounding error.
4. **Sampled batches.** No change at all, by design. If the workload is mostly
   `temp > 0`, this mechanism contributes nothing.
5. **If the tail is not on the critical path** the way the source suggests.
   The archived client numbers (39.37 tok/s short solo prose) imply a step of
   tens of milliseconds; 63 µs of saving is a fraction of a percent. I am not
   claiming a measured phase fraction, only that nothing in the source or the
   archived numbers supports a 3x story from the tail alone.

**Falsifiable condition for 3x or greater:** the tail's collectives would have
to be at least two thirds of a decode step. At bs=1 that means L >= ~2 ms per
round. If someone measures that, this report's conclusion flips and V1/V2
become large wins. Nothing I can see supports it.

## 7. What the prototype proves

`osgt/` implements the source-bound microcode (`native.hpp`: `rank_add`,
`reduce3`, BF16 RNE, `split32`, the greedy pick, the status agreement, each
with a source citation), a deterministic device stand-in and a round/byte
counting fabric (`model.hpp`), the native loop and the three owner variants
(`tail.hpp`), the analytical model (`cost.hpp`), and the tests.

Twelve checks, all passing with the source semantics:

```
reduce-order  nan-priority  bf16-rne  greedy-tie  neg-zero-through-reduce3
shard-order  end-to-end-equivalence  error-agreement  stale-replica
owner-disagreement  hcorr-divergence-property  cost-model-vs-simulation
```

Ten mutations, each caught by at least one targeted test:

```
reduce-order                 caught   (reduce-order, shard-order)
reduce-nan-priority          caught   (nan-priority, neg-zero)
bf16-truncate                caught   (bf16-rne, end-to-end)
tie-highest-id               caught   (greedy-tie)
skip-reduce3-single-nonzero  caught   (neg-zero, shard-order, end-to-end)
stale-replica                caught   (stale-replica)
local-status                 caught   (error-agreement)
local-payload                caught   (end-to-end, owner-disagreement)
shard-link-order             caught   (reduce-order, nan-priority, shard-order)
score-batch-composition      caught   (end-to-end)
```

The tests are anchored to the source's own vectors, not to my own output:
`0.1f, 0.1f, 0.5f -> 0x3f333333` while `(0.5f+0.1f)+0.1f -> 0x3f333334`
(`transport/tests/test_transport.cpp:740-748`), `reduce3(2^27, -2^27, 3) == 3`
and `reduce3(3, 2^27, -2^27) == 0` (`tests/test_reference_math.cpp:119-120`),
and the `test_reduce3_bits` NaN generator with the source's `ordered_add`
reference. The owner variants are compared bit-for-bit against the native loop
on drafts, per-depth score arrays, active masks, draft counts and statuses, on
three states including a ragged one and one with `min_cum_prob > 0`.

Two extra results worth naming:

- The `hcorr-divergence` property shows the mechanism removes a real failure
  mode: perturbing rank 2's h_corr changes the baseline's score array but not
  the owner's, because the peers no longer score at all.
- The cost model is cross-checked against the counted simulation at bs=1,2,4
  including the two-round mode flips, so the tables in section 5 are not
  hand arithmetic.

## 8. Cost of failure

- **Wrong bits.** Every candidate path is behind an exactness test that fails
  on a one-ULP order change, a NaN-payload change, a tie-rule flip or a
  `-0.0`/`+0.0` change. If a real GPU kernel turns out to be
  batch-composition dependent, the end-to-end equivalence test is the shape of
  the check that would catch it on hardware.
- **Stale replica.** Epoch and digest are checked on every use; a model reload
  or cache rebuild without refreshing the replica is `HM_ENGINE_E_PROTOCOL`,
  not a silent fallback.
- **Error divergence.** Statuses are sorted and the first non-OK code wins, so
  two ranks failing differently still agree. A rank that adopts its own status
  or its own payload is a caught mutation.
- **Owner disagreement.** Each rank validates and consumes its own agreed
  payload, and an out-of-range `owner_rank` is rejected rather than defaulted.
- **Extra speculation.** None. The block size, `target_k` and the number of
  proposed tokens are unchanged, so the target verification shape is unchanged.

## 9. First failure and lifetime

First failure in the V1 path is the load-time replica digest/epoch agreement;
a mismatch stops the mode from being enabled at all. At runtime the first
failure is a non-finite candidate dot, which the scoring kernel rejects into
the device-error word and which then surfaces through the existing sorted
status agreement. The replica lives for the engine's lifetime, is allocated at
load (never on the per-token path) and is invalidated by any epoch bump.
Fallback is explicit: the mode is chosen at load, agreed across ranks, and a
precondition violation is a hard error, never a silent switch to the native
path.

## 10. Sampled path

Untouched. The owner path is greedy-only; a sampled slot keeps the native
three-collective loop, including its owner-rotating agreement
(`step_owner = j % 3`, dspine2.cpp:2062) and its sparse-Q bookkeeping. Nothing
in the sampled path is weakened, simplified or routed through the owner. This
is also why the mechanism contributes nothing to sampled workloads, which is
stated as a loss case rather than hidden.

## 11. Future generalization (separate, not built)

1. **Device-side tail walk.** The Tencent reference runs the 7 steps inside a
   graph with no host round trip. HaloMesh still does a host select per depth.
   Removing that is a different, larger lever than the owner change and it
   needs its own exactness argument.
2. **One-sided gather.** V1b's act allgather sends each peer's shard to both
   peers. A true gather-to-owner would halve those bytes. It needs a new
   transport mode; I did not assume one exists.
3. **Ragged-aware sizing.** Independent of the owner, and cheaper to build. It
   should probably go first.
[Local workflow details omitted.]
   specific: any tensor-parallel tail whose only cross-rank work is a
   three-shard element-wise sum can use it. What is model specific is the
   E-cache size, which is what makes V2 expensive here.

## 12. Blockers and dependencies for the coordinator

- **The hardware gate.** Device determinism for identical kernel/shape/input
  on two different nodes is unproved. Without it V1 cannot be enabled.
- **Two unmeasured numbers.** Round latency L at 20 KB, and the effective
  GEMM rate F at `[bs<=16, 1696] x [1696, 5120]`. The whole verdict hinges on
  them.
- **A dependency on the baseline.** If ragged-aware collective sizing lands
  first, V1's byte advantage disappears and only its round advantage remains.

## 13. Reproduction

```
cd work/y06 && ./run.sh
```

Builds with `g++ -std=c++17 -O2 -g -ffp-contract=off -fno-fast-math`, runs the
tests and the cost model on core 5 under `ulimit -f 16384` and
`ulimit -v 460800`, one job, no network. Last run: all 12 checks pass, all 10
mutations caught, exit 0.

Artifacts (relative to `work/y06/`):

- `PLAN.md`
- `REPORT.md`
- `run.sh`
- `osgt/native.hpp`, `osgt/model.hpp`, `osgt/tail.hpp`, `osgt/cost.hpp`,
  `osgt/fixture.hpp`, `osgt/tests.cpp`, `osgt/cost_main.cpp`

sha256 of the sources as built:

```
b0d2b88ee770c7f5997ef75f6104fdff93b52b65ce0e47c15b722bdd5a27bb83  osgt/cost.hpp
b77199e51b3a83b6acec592fc99cc38b42cd1dda6e67450b9411b8aaf3d0198f  osgt/fixture.hpp
f673539541a6d4129582f33ad24df7b3f9ee65687726dea68e03f38162886c97  osgt/model.hpp
de62b7b8cbe7cdc63e5a2142fa0d7a26ed982c9826291a511ef997da4a3137d7  osgt/native.hpp
1c5005ed41bdc267769aac148db406fc338f08e77717b50210fa14500be506f7  osgt/tail.hpp
a1ab91eb8fd54001e99282ddc1cda717b1d9ccbd890e64129438220b5132c37b  osgt/cost_main.cpp
f7218e8985c7337eff3b3eba2c3dbd585d76dfe7c66c113b67064e42a5f5c248  osgt/tests.cpp
d4d1715ca6d1451dde6446e644b183ec9de64155a644829de72915921c0c58d9  run.sh
```

## 14. Limitations

- The device kernels are a deterministic host stand-in. The prototype proves
  the ownership, the reduction order and the protocol; it does not prove that a
  real gfx1151 kernel is bit-reproducible across nodes or across launch
  compositions.
- No speed was measured. Every time number in this report is a round count or
  a byte count multiplied by an assumed L, W or F.
- The tail's share of a decode step is not measured. I did not assume one; I
  reported the absolute saving and let the reader divide by a step time.
- Only greedy is covered. Sampled is untouched and therefore unproven by this
  work.
- Ragged-aware sizing is modelled, not built, and its row-compaction step is
  untested.
