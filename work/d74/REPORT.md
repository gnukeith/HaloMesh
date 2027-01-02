# D74: TP-exact owner-route expert placement across 3 unified-memory ranks

CPU-only model/prototype, `work/d74/proto.py`, numpy 2.5.5, Python 3.15.2. No hardware runs, no target claims. Level L1 math + L2 simulation. All times below use the explicit assumptions in `proto.py` (HBM 300 GB/s/rank, link 20 GB/s, 20 TFLOP/s/rank, `L=40`); sweep in the last table.

## 1. What the sources actually do

| source (rev) | mechanism read | D74 takeaway |
|---|---|---|
| reference-v8 `kernels/runtime/src/loader.cpp:620-640`, `math.cpp:19-27` | `split32_extents(kMoeInter=2304)` -> rows 768/768/768 on w1/w3, columns 768 on w2; scales follow; **6,266,880 B/rank/expert/layer**, full 18,800,640 B | TP already splits every active expert **exactly** 1/3; EP minimum max-rank read is `ceil(active/3)` full experts = TP + discretization |
| reference-v8 `hip/selection.hpp:91-105`, `hip/linear.hip:2387-2398`, `transport/src/reduce3.hpp:27-34,237`, `rdma_fabric.cpp:3826-3850` | route order = ascending expert id, shared added last (`sum + partial[i]`); rank slots `p[0..2]=rank`; `((r0+r1)+r2)` then BF16 RNE | exact contract: `A_r = fold_routes_sorted(y[e,r]) + S_r`; `bf16((A0+A1)+A2)`; route-outer fold is a different expression |
| DeepInfer `eplb_schedule.py:10-48,97-163`, `eplb/policy.py:15-95`, `shuffle.py:78-112` (`cdd32f0`) | greedy replica: add copy minimizing `sum_t max_e counts[t,e]/copies[e]`; placement minimizes `sum_t max_rank load` with capacity; intranode shuffle plan (intra copy, remote rep slot, local fills) | planner ported to `proto.py`: replica_assign + batch_greedy_place + swap refine; shuffle shows copy-once then local-fill |
| FreeToken `moe/placement.py:1-15,56-160` (`36ef113`) | every rank holds one interval of every expert + bank/pool; allreduce partials; CPU pools optional | same TP contract as v8; CPU pool is optional lane, not free |
| project-maya `hy4/hy4_tp_hot.hpp:25-82`, `qwen4moe/q4_dev_tiers.h:249-269` (`ccad281`) | TP hot `slot_of[gpu][e]`, CPU lane, greedy hot swap by score ratio+margin; `judge()` hysteresis | replica/swap cost-aware placement; our swap control uses same idea with 18.8 MB copy |
| ktransformers `sft/placement.py:34-127`, `gpu_offload.py:143-185,241-253` (`ae67a6b`) | LPT whole-expert GPU/CPU split with `hot_owner`; CPU partial slab + rank-ordered sum | CPU-lane negative control; `c_cpu/c_gpu` default 6.6/2.5 = 2.64 |
| Strata `split/src/expert_residency.hpp:21-58` (`464a7bd`) | residency by byte pool, stable ties, per-pool window floor | reason to keep per-layer slot pools; replicate only active hot experts |

Primary URLs (snapshots local + public revision): `https://github.com/deepseek-ai/DeepInfer` @`cdd32f0ce5827ccdb817745d961d27c5353ec61e`; `https://github.com/FlashML-org/FreeToken` @`36ef113b9733b5b7464d7fdcf4b01a43e7b22fd6`; `https://github.com/Niko1221/Strata` @`464a7bde8c67caf98a65a971fa8bc9856720941c`; `https://github.com/mw00/project-maya` @`ccad28156d673d34e767ceaacef4e43f4d0fe7c8`; `https://github.com/kvcache-ai/ktransformers` @`ae67a6b0d5b55a13d557dcd6ee5a8af20e8b7876`.

## 2. Numeric order (prototype `numeric_tests`)

Contract: owner computes the 3 slice partials per route (same w1/w3 slice kernels, route weight in BF16 mid as v8), returns `3*H*4 = 61,440 B` per route; combiner reorders by ascending expert id in a bounded buffer, folds per-slice route sums, adds shared slice last, does `(A0+A1)+A2` -> BF16 RNE.

- 400 trials x 24 lanes (mix normal, 1e3/4/1e-2 multi-scale, cancellation, power-of-two deltas): **exact-protocol bit mismatches = 0 / 9,600** (random arrival permutations).
- Pre-reduced owner return `y_e=((p0+p1)+p2)` then route fold: **6 / 9,600 elements wrong**, 6 trials. First: trial 6 elem 3 slices `[-264.5244, +264.5244, -0.10525]` -> v8 `bb11` (-0.0022125) vs pre `bb10` (-0.0021973).
- Minimal fp32 counterexample (`TK=6, zero pad`): slice0 `2^24`, slice1 `[1,1]` on two routes, slice2/shared 0 -> v8 `16777218`, pre-reduced `16777216` (delta 2; BF16 same at this magnitude, 65536 ulp). Hand/finite-precision only; NaN/signed-zero follow `rank_add`/`pack_rne`.
- If pre-reduced accepted: route wire 20,480 B (~1/3), `epPre_ms` still loses to TP (zipf 30.97 vs 26.96 ms/step; hot1_r8 R6 38.95 vs 35.00).

## 3. Bounded reorder buffer (`buffer_study`)

- Per-row worst-case occupancy for topk=6 is `topk-1=5` records (reverse expert arrival); record 61,440 B -> 0.3072 MB/row; chunk 64 rows = **19.66 MB**, 4096-row block = 1.258 GB.
- Natural `zipf_r8` image step 20: per-row high water `[0,1,1,1,1,2,1,1]` max2; cap1 had 1 stall event, cap>=2 zero. Reverse-arrival stress: all 8 rows need 5; cap<=4 shortfall 8/8 rows -> backpressure credits (no silent drop/reorder).
- Backpressure rule: stream rows in 64-row tiles, 5 slots/row (or per-row credit of 5), apply pressure upstream; larger tile = less barrier overhead, more bytes.

## 4. Placement/model results (per layer/step, ms for 40 layers)

`greedy` = whole experts, per-step peak greedy, R=0 (no extra memory). `elastic` = DeepInfer replica + peak placement + swap refine; copies forced distinct ranks, max 3/logical expert; R per layer *40 cost: R3=2.26 GB cluster, R6=4.51 GB, R12=9.02 GB.

| workload | TP ms | contiguous | greedy R0 | elastic R3 | R6 | R12 | best EP vs TP |
|---|---:|---:|---:|---:|---:|---:|---:|
| uniform_r8 | 39.42 | 49.12 | 43.56 | **42.96** | 43.17 | 43.21 | 0.917x |
| hot1_r8 (30% e0) | 35.00 | 44.89 | 41.34 | 40.32 | **40.27** | 40.48 | 0.870x |
| zipf_r8 s=1.15 | **26.96** | 61.95 | 32.29 | 33.65 | 34.92 | 35.91 | 0.835x |
| hot16_r8 | 36.90 | 52.39 | **41.43** | 41.59 | 41.78 | 42.27 | 0.890x |
| move4_r8 (12-step) | 34.94 | 43.94 | 43.30 | 41.75 | **40.77** | 40.95 | 0.857x |
| hot1_r1 | 5.83 | 9.17 | 6.03 | 6.03 | 6.03 | 6.03 | 0.967x |
| hot1_r64 | 189.70 | 214.66 | 217.64 | **210.54** | 212.57 | 211.79 | 0.895x |

- Skew is the lever: contiguous `e*3//E` puts Zipf hot ids 0..127 on rank0 -> peak 41.4 routes, 458 MB/layer (2.32x TP read); greedy R0 -> 16.3 routes, 225 MB (1.14x TP read). Elastic helps only where a single expert has enough routes/step to split: hot1_r8 -2.6%, move4_r8 -5.8%, hot1_r64 -3.3% vs greedy; on zipf it **hurts** (+4%, active slots 30.6 -> 32.8 from both copies active) and on R12 hot1_r1 redundant copies add reads. Uniform R3's 1.4% is packing noise for 2.26 GB.
- TP still wins every cell: TP read is exactly mean `distinct/3 * slice`; EP max >= `ceil(active/3)*full` plus route-return wire (exact 3-slice ~9x TP tx at topk6, pre-reduced ~3x); prefill hot1_r64 compute-balance win (R3 routes 128 vs 144) only narrows read gap.

## 5. Negative controls / dynamics

- **Misprediction**: hot1 R6 plan deployed on moving trace: 44.04 ms vs local greedy 43.30 (+1.7%); swap study oracle 41.75, static 44.18, periodic stale-global 43.43 ms.
- **Dynamic swaps**: periodic replan moves 1436 slot-owner changes over 7 transitions; x40 layers x18.8 MB = 1.08 TB /20 GB/s = **54.0 s** for 2.43 ms/step saved over 96 steps (~0.23 s) -> reject online weight swaps; prefer static per-layer plan + route arbitration.
- **CPU lane (kt-style)**: greedy R0 peak 17.58 vs mean 16 -> 9.0% routes offloaded; extra 1.62 ms/step at 2.64x ratio (host bandwidth not charged) vs elastic R6 peak 16.38 with 0 CPU route. CPU lane only if CPU has spare BW and R cost denied; CPU-free path needs R or accept peak.
- **Pre-reduced wire**: still loses TP; `hot1_r8` R6 38.95 vs TP 35.00, zipf 30.97 vs 26.96. Exact 3-slice is required for parity and already not wire bound at 20 GB/s for 8 rows (wire 1.2–1.4 MB/step vs read 225–293 MB).
- **Sensitivity** zipf_r8 link 5/10/20/40 GB/s x HBM 150/300/600 GB/s: TP wins all 12 (serial 0.65–0.87x; overlap lower bound 13.48–52.61 ms TP vs 14.99–60.0 EP). Best EP is R0 greedy every cell (no replication).
- **Buffer negative**: cap<5 under reverse arrival; natural cap1 1 stall.

## 6. Exactness proof sketch (finite FP32)

v8: per rank `A_r = fold_{e in sorted routes}(p_{e,r}) + S_r` (sequential f32 adds), `out = bf16_rne(f32(f32(A0+A1)+A2))`. Owner exact returns raw `p_{e,r}` records; reorder buffer emits sorted order; combiner executes same additions in same order; owner mid is BF16 after slice W1/W3 with route weight as v8 (only ownership changes). Replicas hold identical bytes -> owner rank choice cannot alter `p_{e,r}`. Pre-reduce changes expression to `fold_e(fold_r(p)+...)`; counterexample above.

## 7. Future isolated hardware protocol

3x gfx1151 over RDMA, same v8 weights/routes/temp>0: A=v8 TP, B=owner EP R0/R3/R6; 40 layers; 8 slots. Capture per layer/rank route histogram, active slots, bytes, wire, buffer high-water, stalls. Require bitwise greedy + same sampled draw vs v8 (fixed seed) before timing; measure cold/warm TTFT, solo + 8 sessions decode, slowest stream/p99 ITL, 409k prefill, queued under decode; 5 interleaved pairs each. Keep B only for layers/workloads where planner predicts max-rank read/compute drop > wire+barrier and R fits spare; fallback per layer to TP; fail-closed no CPU lane.

## 8. Limitations

Toy numeric vectors, not real expert GEMM output; shared TP slice assumed; no attention/KV/Engram/queue; no measured BW/link/FLOPs; owner route return queue modeled per owner only for buffer study; replica planner balances route counts not active-slot bytes (hot1_r64 greedy vs contiguous shows the miss); swaps priced at whole-expert bytes over one link, no overlap; no cross-architecture L7 claim.

## 9. Reproduce / artifacts

```sh
cd work/d74
taskset -c 14 python3 proto.py > run_final.txt   # deterministic; 0.6 s
sha256sum -c SHA256SUMS
```

`proto.py` (model+prototype), `PLAN.md` (pre-work plan), `run_final.txt` (captured output, `RESULT_SHA256` inside), `REPORT.md`, `SHA256SUMS`.
