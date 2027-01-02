# X04 PLAN — challenge the global W13→W2 intermediate barrier

## 0. Scope and inputs
Owned lane: `work/x04`, CPU 3, one job. Read-only inputs used: `cycle/b03`, `cycle/d73`,
`cycle/upstream` (not needed), `reference-v8/kernels` (hip + runtime + include).
No HIP build, no Cargo, no deployment, no approvals, no network.

## 1. Current full path (from source, not memory)

Backbone MoE geometry (`runtime_internal.hpp:50,236`; `loader.cpp:609-640`):
`kHidden = 5120`, `kMoeInter = 2304`, rank-local intermediate `768`, `kExperts = 384`,
`kTopK = 6`, one shared expert (`id == experts`).

`forward.cpp:1500-1622 do_ffn` picks a family by row count:

| rows | family | entry point |
|---|---|---|
| `>= grouped_min (65)` | grouped prefill | `hm_moe_grouped_prefill[_u2]` |
| `2..16`, tier1 | fused dedup | `hm_topk6_dedup_schedule[_u2]` |
| `17..64` | dedup | `hm_moe_decode_dedup[_u2]` |
| `1` | persistent_fast m1 | `hm_moe_persistent_fast_route[_u2]` |

So the 1–8-session decode regime is **dedup (m=2..64) plus persistent_fast (m=1)**.
Both are `launch_dedup` / `launch_moe<true>` in `hip/linear.hip`.

### The barrier, exactly
`launch_dedup` (`linear.hip:2409-2504`) runs, in one stream:

1. `route_schedule[_and_quant]` / `dedup_schedule[_and_quant]` — schedule + quantize input.
2. `project<true>()` = **W13**: `dedup_project<M,true,false,..>` grid `(24, min(6m,384))`
   then `dedup_shared_long<true,..>` / `dedup_project<M,true,true,..>` grid `(24)`.
   Writes `mid[job][b]` = 68-byte E4M3 group, `b = blockIdx.x ∈ [0,24)`.
3. **Kernel launch boundary. Every `mid` group of every job must be retired.**
4. `project<false>()` = **W2**: `dedup_project<M,false,false,..>` grid `(5120/cols, min(6m,384))`
   then `dedup_shared_long<false,..>` / `dedup_project<M,false,true,..>`.
   Reads all 24 `mid` groups of a job into LDS in one tile, emits BF16 `partial`.
5. `dedup_reduce` — FP32 sum of 6 routed partials in ascending-expert order, shared last.

`persistent_fast` (`linear.hip:1339-1413`) is the same shape with 3 launches at m=1
(`route_and_quant`, `moe_fast_w13_all`, `moe_fast_w2_routed`) and 5 at m=2..8.
`persistent` (`linear.hip:848-919`) is the *only* v8 family that already streams:
cooperative grid + per-job `ready[]` counter + spin-wait, `poll_limit` + `HM_TIMEOUT`.

### The reduction order that must not move
* W13 (`dedup_rows` First, `hidden_value` Fast): 32 lanes, lane `l` owns groups
  `l, l+32, …` ascending (5 groups at k=160), then `sum_wave<32>` (masks 16,8,4,2,1).
* Activation: `finish_hidden` = nonfinite reject on `bf16(gate)/bf16(up)`, then
  `expand(bf16(projected_swiglu(gate,up) * route))`; `quant_group` = one UE8M0-style
  `activation_scale` over **32** values, `round_e4m3`, 16 pairs + 1 scale = 68 bytes.
* W2 (`dedup_rows` !First, `projection<false,true>`): **8 lanes**, lane `l` owns groups
  `l, l+8, l+16` ascending (3 groups at h=24), then `sum_wave<8>` (masks 4,2,1),
  then `store(..., HM_BF16, ...)` — a BF16 round per slot.
* Reduce: `sum=0; for j<6: sum += expand(partial[ascending expert]); out = sum + expand(partial[shared])`.

Key structural fact: **both W13 and W2 lane chains are per-lane ascending, and the
cross-lane combination is a fixed XOR tree applied only at the end.** So a consumer
may take groups in *any* arrival order and still be bit-exact **iff** it enforces
each lane's own ascending order. That is the whole exactness question.

## 2. Work to remove
The launch boundary at step 3, by letting W2 partials consume `mid` tiles as
quantization groups finish. Candidate forms:

* **A. rounds-of-8 streaming** — one kernel, per-list `ready` counter, W2 lane `l`
  consumes round `r` after groups `8r..8r+7` of that list are published.
  Order-preserving by construction. Needs co-residency (cooperative/persistent grid).
* **B. residue-class split** — 8 W2 launches, launch `ρ` owns groups `ρ, ρ+8, ρ+16`,
  then a tree kernel. Order-preserving. Needs per-lane FP32 accumulators in memory.
* **C. per-list fusion** — one block owns one expert list, does W13 then W2 with `mid`
  in LDS. No cross-block sync at all. Grid collapses to `L` blocks.

## 3. Assumptions (each falsifiable)
A1. Decode at 1–8 sessions is weight-bandwidth bound. Test: hardware counters /
   per-phase timing. If W13 or W2 runs below ~50% of achievable DRAM BW, overlap pays.
A2. Weight bytes per dispatch are already minimal (b03's executed-reads model:
   one staged read per distinct expert at `rows_per_read = 64`). Test: b03 oracle.
A3. `mid` + `partial` traffic is negligible against weight traffic. Test: arithmetic
   below, no hardware needed.
A4. `HM_TARGET_WGPS ≈ 20` (test_v16.cpp uses 20). Resident capacity for 1024-thread
   blocks is then ~40, i.e. far below the 1288–3136 blocks the two phases launch.

## 4. Conditional end-to-end opportunity
If A1 fails (both phases latency-bound) and A is buildable, perfect W13/W2 overlap
gives `max(W13,W2)` instead of `W13+W2`. W13:W2 weight bytes = 2:1, so the ceiling is
**1.5× on the MoE phase**, not 3×, and not on whole decode. If A1 holds, the ceiling
is `1 + (1 - utilisation)`, i.e. a few percent.

## 5. Counterargument to my own idea
`mid` is `168·m` groups = `11,424·m` bytes written and read. Weight bytes are
`L·6,266,880 + 11,808,000` per dispatch. At m=1 that is 22,848 B vs 49.4 MB (0.046%);
at m=8, 182,784 B vs 312.6 MB (0.058%). Removing the barrier removes at most 0.06% of
traffic. Any exactness-preserving split of W2's K reduction must materialise per-lane
FP32 accumulators: `2·8·4·5120·7m = 2,293,760·m` bytes — **100× the mid traffic it
replaces**. So the mechanism can only pay through overlap, and only if A1 fails.

## 6. Minimal disproof
Executable CPU differential that reproduces the v8 order bit-exactly and then shows
(a) rounds-of-8 streaming is identical, (b) arrival-order accumulation is not,
(c) lane regrouping is not, (d) torn quantization groups are not, (e) 8-wide scales
are not. Plus hand-checkable FP32 counterexamples.

## 7. Exactness
Bitwise equality on the full FP32 output vector. No tolerance anywhere. Negative
controls must differ, otherwise the test is not discriminating.

## 8. Independent validation
The artifact is self-contained and reproducible from a fixed seed; `REPORT.md`
records the command, checksums and the negative-control verdicts. Blind review is a
separate task; I do not self-approve.

## 9. Future isolated hardware protocol (not executed here)
On one node, one layer, m=1 and m=8: time `project<true>()` and `project<false>()`
separately with events; read DRAM read bytes and achieved BW per phase; compare
`mid`+`partial` bytes to weight bytes. If achieved BW ≥ 80% of ceiling in both phases,
X04 is dead for that shape. If ≤ 50%, estimate the overlap win before writing any kernel.

## 10. Retention and fallback experiment
Fallback = keep the barrier, merge only the *launches* (W13 routed+shared into one
kernel, W2 routed+shared into one kernel). Zero order change, no cooperative grid,
no spin-wait. Measure it first; if it captures most of the win, the streaming design
is unnecessary risk.

## 11. Artifacts
* `w13_w2_stream.cpp` — order differential + minimal counterexamples.
* `traffic_model.cpp` — resource/traffic multipliers per family and row count.
* `x04_stream_w2.patch` — isolated, uncompiled source patch for form A.
* `REPORT.md`.