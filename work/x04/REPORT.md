# X04 REPORT — the global W13→W2 intermediate barrier

## Verdict

**A fused streaming W13→W2 is exactly order-preserving and can be written. It cannot
plausibly move overall decode.** The reason is arithmetic, not engineering: W13 carries
exactly two thirds of the MoE weight bytes and W2 exactly one third, so *perfect* overlap
of the two phases is capped at **1.500×** on the MoE phase — not 3×, and not on the whole
decode step. The intermediate the barrier protects is **0.046%–0.079%** of the weight
traffic it sits inside. Every exactness-preserving way of splitting W2's K reduction
across launches costs **104×–202×** the intermediate traffic it removes.

Evidence level: **L1 (math) + L2 (CPU simulation of the real order)**. No hardware, no
HIP build, no measurement. Nothing here is a speed claim.

---

## 1. What the barrier actually is

`forward.cpp:1500-1622` picks the family by row count, so the 1–8-session decode regime
is **dedup** (`m = 2..64`) plus **persistent_fast** (`m = 1`):

| rows | family | entry | launches |
|---|---|---|---|
| 1 | persistent_fast m1 | `hm_moe_persistent_fast_route[_u2]` | 3 |
| 2–4 | dedup `run<4>` | `hm_moe_decode_dedup[_u2]` | 6 |
| 5–8 | dedup `run<1,16,8>` | `hm_moe_decode_dedup[_u2]` | 6 |
| 9–16 | dedup `run<3>` | `hm_moe_decode_dedup[_u2]` | 6 |
| 17–64 | dedup `run<3,64[,64]>` | `hm_moe_decode_dedup[_u2]` | 7 |
| ≥65 | grouped prefill | `hm_moe_grouped_prefill[_u2]` | 6 |

Inside `launch_dedup` (`linear.hip:2409-2504`) the sequence is schedule+quantize → **W13**
(`project<true>()`: routed grid `(24, min(6m,384))` + shared grid `(24)`) → **launch
boundary** → **W2** (`project<false>()`) → `dedup_reduce`. Every `mid` group of every job
must retire before any W2 block reads it. `launch_moe<true>` (`linear.hip:1339-1413`) has
the same shape. Only `persistent` (`linear.hip:848-919`) already streams, using a
cooperative grid plus a per-job `ready[]` counter and a `poll_limit`/`HM_TIMEOUT` spin.

### The order that must not move
* **W13** (`dedup_rows` First, `linear.hip:2094-2177`; `hidden_value` Fast, `798-845`):
  32 lanes, lane `l` owns groups `l, l+32, …` ascending (5 groups at `k=160`), then
  `sum_wave<32>` (masks 16,8,4,2,1).
* **Activation** (`finish_hidden`, `793-796`; `quant_group`, `681-695`): nonfinite reject
  on `bf16(gate)`/`bf16(up)`, then `expand(bf16(projected_swiglu(gate,up)*route))`, then
  **one** `activation_scale` over **32** values, `round_e4m3`, 16 pairs + 1 scale = 68 B.
* **W2** (`dedup_rows` !First, `2094-2171`; `projection<false,true>`, `750-784`):
  **8 lanes**, lane `l` owns groups `l, l+8, l+16` ascending (3 groups at `h=24`), then
  `sum_wave<8>` (masks 4,2,1), then a **BF16** store per slot.
* **Reduce** (`dedup_reduce`, `2386-2396`): `sum=0; for j<6: sum += expand(partial[ascending
  expert]); out = sum + expand(partial[shared])` — shared last, as a separate add.

Both reductions are **per-lane ascending chains with a fixed XOR tree applied only at the
end**. So arrival order is free; each lane's own order is not.

---

## 2. Exactness result (executable)

`w13_w2_stream.cpp` ports the above bit for bit at real geometry
(`k=5120, h=768, topk=6, experts=384`, 68-byte groups) and compares variants against the
barrier version. **96/96 checks pass, 0 failures.**

| variant | FP32 slot sums differing | FP32 output differing | verdict |
|---|---|---|---|
| **stream rounds-of-8** | **0 / 35 840 – 71 680** | **0 / 5 120 – 10 240** | **bit-identical** |
| stream arrival-order | 2 441 – 5 998 (≈7%) | **0** | unsafe, but invisible at the output |
| regroup 16 lanes | 2 483 – 5 120 (≈7%) | **0** | unsafe, but invisible at the output |
| regroup 4 lanes | 7 683 – 15 670 (≈22%) | 0 – 1 | unsafe |
| torn group scale | 30 715 – 61 437 | 5 118 – 10 240 | unsafe |
| torn group pairs | 35 840 – 71 680 (all) | 5 120 – 10 240 | unsafe |
| mid scale 8-wide | 35 719 – 71 017 | 5 119 – 10 240 | unsafe |
| reduce in slot order | — | 59 – 675 | unsafe |

Shape coverage: `m ∈ {1,2,4,8}` × `{uniform, zipf, skew}`; all 5 120 output columns at
`m ≤ 2`, stride 4 (1 280 columns) at `m ≥ 4`.

**The rounds-of-8 form is exactly order-preserving.** Publish groups in ascending order,
let lane `l` wait only for round `r` before adding group `8r+l`: its chain is still
`((d_l + d_{l+8}) + d_{l+16})` and `sum_wave<8>` still runs last. Nothing moves.

### 2.1 A finding that matters more than the headline
The BF16 per-slot store (`linear.hip:2169,2239`) **hides K-reduction reordering at the
output**. Arrival-order streaming corrupts ≈7% of the FP32 per-slot sums and **0** of the
10 240 FP32 layer outputs in every shape tested. A parity test written at the layer output
would pass a broken implementation. **Any streaming W2 must be gated on the pre-BF16 FP32
per-slot sums, not on the layer output.** This is the same trap `b03/oracle.py:396-401`
documents for the reduce order.

### 2.2 Minimal counterexamples (hand-checkable, printed by the artifact)
```
(a) lane chain {2^24, 1, -2^24}:  ascending ((2^24+1)-2^24) = 0.0
                                  descending ((2^24-2^24)+1) = 1.0
(b) 8 lane values {2^24, 1, -2^24, 0,0,0,0,0}:
                                  sum_wave<8> XOR tree = 1.0
                                  sequential 8-lane     = 0.0
(c) 32-wide group peak 4.0 -> scale 1.5625e-2 ; peak 1e-3 -> scale 3.8147e-6
    a torn read that mixes pairs from one group with the other's scale
    multiplies every product by 2.44e-4
```
(a) is why arrival-order streaming is unsafe; (b) is why lane regrouping is unsafe; (c) is
why the 32-wide quantization-group bound is not negotiable.

---

## 3. Hard resource and traffic multipliers

From `traffic_model.cpp` (pure arithmetic on source constants; b03's byte model agrees).

| m | routing | L | weight/dipatch | mid w+r | mid/weight | all non-weight | W13:W2 |
|---|---|---|---|---|---|---|---|
| 1 | uniform | 6 | 47.12 MiB | 22.31 KiB | **0.0462%** | 0.358% | 2.000 |
| 2 | uniform | 11 | 77.00 MiB | 44.62 KiB | 0.0566% | 0.439% | 2.000 |
| 4 | uniform | 24 | 154.70 MiB | 89.25 KiB | 0.0563% | 0.437% | 2.000 |
| 8 | uniform | 46 | 286.18 MiB | 178.50 KiB | 0.0609% | 0.472% | 2.000 |
| 8 | zipf | 35 | 220.44 MiB | 178.50 KiB | 0.0791% | 0.613% | 2.000 |
| 8 | skew | 6 | 47.12 MiB | 178.50 KiB | 0.3699% | 2.867% | 2.000 |

**W13:W2 is exactly 2.000 in every case**, because W1 and W3 are both `[768,5120]` and W2
is `[5120,768]`. That fixes the overlap ceiling at `(2+1)/max(2,1) = 1.500×` on the MoE
phase, for every row count and every routing distribution. No streaming design changes it.

### 3.1 The multiplier that kills the split-launch designs
W2's reduction is 8 lanes × 3 groups then `sum_wave<8>`. Splitting it across launches
forces 8 FP32 chains per `(job, col)` through memory:
`8 × 4 × 5120 × 7m = 1 146 880·m` bytes, written and read.

* **residue-class split** (8 W2 launches + tree kernel): `2·acc + 8·mid` = **104.39×** the
  mid traffic it replaces. At m=8 that is 18.20 MiB added to save 178 KiB.
* **round split** (3 W2 launches, 2 accumulator boundaries): `4·acc + 3·mid` = **202.28×**.
* **single-kernel spin-wait** (chain stays in registers): 0 extra traffic, but see 3.2.

### 3.2 The resource multiplier that kills the single-kernel design
Streaming needs the producer and the consumer co-resident, which is what `persistent`
gets from `hipLaunchCooperativeKernel`. A cooperative grid is capped at the resident
capacity. Today the two phases launch far more blocks than that:

| m | W13 blocks | W2 blocks | total | per-list fusion (mid in LDS) |
|---|---|---|---|---|
| 1 | 168 ×1024 | 80 ×512 | 248 | **7** (0.35/WGP) |
| 2 | 312 ×1024 | 2 080 ×256 | 2 392 | **12** (0.60/WGP) |
| 4 | 600 ×1024 | 4 000 ×256 | 4 600 | **25** (1.25/WGP) |
| 8 | 1 176 ×1024 | 1 960 ×1024 | 3 136 | **47** (2.35/WGP) |

Per-list fusion (one block owns one expert list, W13 then W2 with `mid` in LDS) needs no
cross-block sync and no accumulators, but the grid collapses to `L+1` blocks — 0.35
blocks/WGP at m=1. The alternative that keeps a large grid is the cooperative one, which
caps it. There is no design that keeps both.

`HM_TARGET_WGPS = 20` is taken from `tests/test_v16.cpp:140`; the real resident capacity
per WGP is not in the supplied source and is not asserted here.

---

## 4. Could the exposed work move overall decode?

**No.** Three independent bounds, each sufficient:

1. **Ceiling 1.500×, structural.** W13:W2 = 2:1 by matrix shape. Perfect overlap of two
   bandwidth-bound phases is 1.0×; 1.5× requires both phases to be *fully latency-bound*,
   which no evidence supports.
2. **Bytes at stake: 0.06%.** Removing the barrier removes `2·mid` = 178 KiB of 286 MiB at
   m=8. Even `partial` (1 120 KiB) plus `mid` plus input is 0.47%.
3. **Launches at stake: 2 of 6.** Merging W13 routed+shared and W2 routed+shared removes
   two launches. At the archived 8-session rate (8.64 tok/s slowest stream → 2.89 ms per
   MoE layer if MoE were the whole layer, which it is not), ~5 µs per launch is ≈0.35%.

Consistency check, not a measurement: 286.18 MiB / 2.89 ms ≈ 104 GB/s, which is in the
range where a unified-memory rank would already be bandwidth-bound. The archived client
numbers are observations, not a cost breakdown, so this only says the barrier is *not
obviously* the limiter.

### Falsifiable conditions for ≥3×
X04 alone cannot reach 3× — the 1.5× ceiling is arithmetic. It would need all of:
(a) W13 and W2 each running at ≤50% of achievable DRAM read bandwidth, measured with
counters; (b) the MoE phase being ≥90% of layer time; (c) the cooperative grid losing
nothing versus today's 248–3 136 blocks. All three are measurable; if (a) fails, the
mechanism is incremental by construction.

---

## 5. Viable alternative

**Do the safe, non-streaming half first: merge the paired launches.** Fold W13 routed and
W13 shared into one kernel, and W2 routed and W2 shared into one kernel. Each block keeps
the same columns, the same lane map and the same chain order, so **no arithmetic moves at
all** — no cooperative grid, no spin-wait, no accumulators, no deadlock surface. That is
2 of 6 launches, bounded at ≈0.35% at m=8. It also gives a clean A/B: if a launch merge
captures the win, streaming was never the mechanism.

**The real lever in this neighbourhood is not the barrier.** Weight bytes per token fall
with row count: 47.12 MiB/token at m=1 versus 35.8 MiB/token at m=8 uniform. At m=1 the
shared expert alone is 11.25 MiB of 47.12 MiB (23.9%) for a single row. Those belong to
the concurrency and speculation lanes, not here — flagging as a dependency, not a claim.

**Smallest next implementation** (hardware, one node, not run here): wrap `project<true>()`
and `project<false>()` in `launch_dedup` with events, and read DRAM read bytes per phase,
at m=1 and m=8. If achieved bandwidth is ≥80% of ceiling in both phases, drop X04 for
those shapes. That is ~20 lines of instrumentation and settles the question.

---

## 6. Mistral portability

**Justified to port the argument, not the constants.** `reference-v8` contains no Mistral
path — only the 384-expert / topk-6 backbone and an MTP head (`kMtpExperts`, `kMtpTopK`).
`d73/w2_skip_model.cpp` covers BF16 + MXFP4 ReLU² Mistral.

* **Ports:** the activation is elementwise per intermediate column and is applied inside
  `finish_hidden` *before* `quant_group`, so it never enters a reduction order. The
  32-wide quantization group and the per-lane-ascending + XOR-tree structure are
  structural. The **W13:W2 = 2:1 ratio and therefore the 1.500× ceiling also port**, since
  they follow from gate/up/down matrix shapes alone.
* **Does not port:** expert count, topk, intermediate width, whether W2 uses 8 lanes × 3
  groups, and whether a shared expert exists. All must be re-derived.
* **Blocker:** `d73` documents two different activation rounding paths (Triton clamp-then-
  one-BF16-cast versus official-moe clamp-to-BF16-then-relu²-in-BF16). A Mistral streaming
  consumer must first pin which one ships, or the differential has no fixed reference.

---

## 7. Cost of failure

* **Arrival-order streaming** (the obvious implementation): ≈7% of per-slot FP32 sums
  wrong, ≈0% of layer outputs visibly wrong per step. It would ship, pass an output-level
  parity test, and corrupt tokens at a low rate indefinitely.
* **Cooperative grid without enough residency:** deadlock, or `HM_TIMEOUT` after
  `poll_limit` spins. `persistent` already carries that risk; extending it to a
  248–3 136-block grid is a different magnitude.
* **Residue split:** +104× intermediate traffic, i.e. a guaranteed regression.
* **Mid scale 8-wide or a torn group read:** 100% of outputs wrong, magnitudes ~1e9.

---

## 8. Reproduce

```
g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -o w13_w2_stream w13_w2_stream.cpp
ulimit -f 16384 && taskset -c 3 ./w13_w2_stream 8 > run.log 2>&1      # 96 checks, PASS
g++ -std=c++20 -O2 -Wall -Wextra -o traffic_model traffic_model.cpp
taskset -c 3 ./traffic_model > traffic.log 2>&1
```

| artifact | sha256 |
|---|---|
| `w13_w2_stream.cpp` | `3107b07514c1eab65dc011a93095f012ab3f2da20ba7132aead415362289d13a` |
| `run.log` | `5bd1f2759bc80d194ef3308ba4fb38a86580fb2721ac8175978970f0f26b6bfe` |
| `traffic_model.cpp` | `b630a9a2381b4183dd91e2f6ce44d44330fe13dcbfad4265e931880cb03cf9c1` |
| `traffic.log` | `fdec433a017bc9ea889d7c6820f2ef7654ec2a1684394c0dce508382888c1310` |
| patch base `linear.hip` | `d9f3d8da85752611da77bfbe4f81159935b48e4a86efbba917f945b79ab0df8a` |

`x04_stream_w2.patch` is a 54-line unified diff against a scratch copy of
`reference-v8/kernels/hip/linear.hip` (base checksum above). It adds `projection_rounds`,
the round-ordered W2 consumer, and nothing else. **Not compiled, not applied to the
worktree, not reviewed, not deployable.** It is a sketch for review, not a change.

## 9. Limitations

* `fdot2` is modelled as `acc + (a0*b0 + a1*b1)` with one rounding on the inner sum. Both
  variants call it identically, so the reordering verdict does not depend on the
  convention — but the absolute values are not a silicon reference.
* Weights and activations are hash-generated, not checkpoint data. W1/W3 scales are kept
  in a narrow band so the SwiGLU clamp does not saturate; W2 carries the wide range
  (2^-55…2^+31) that makes reordering observable. With a narrow W2 band the negative
  controls stop discriminating — that failure mode is real and is why §2.1 exists.
* E4M3 NaN weight encodings are skipped rather than exercised; v8 rejects them
  (`fp8_nan_flags`, `linear.hip:1071`).
* Columns at `m ≥ 4` are sampled at stride 4; `m ≤ 2` is exhaustive.
* No hardware, no counters, no timing. Nothing here is a speed claim.
* Resident blocks per WGP and real achieved bandwidth are unknown from the supplied
  source. `HM_TARGET_WGPS = 20` is the source's own test value, not a verified capacity.
* Independent review has not happened. This is not self-approved.