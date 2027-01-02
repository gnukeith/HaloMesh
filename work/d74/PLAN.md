# D74 plan: TP-exact owner-route expert placement on 3 ranks

## Current full path / cost (reference-v8, read source)
- Routed expert weights are split along intermediate dim 2304 = 3x768 (`split32_extents`, loader.cpp:620-640, math.cpp:19-27). Every rank holds 1/3 of every expert: 6,266,880 B/rank/expert/layer (3x5,898,240 weights + 3x122,880 scales), full 18,800,640 B.
- `do_ffn` computes rank-local fp32 partial for its slice for all rows/routes (forward.cpp:1502-1632), reduces per-row routes in ascending expert-ID order then shared last (`expert_order` selection.hpp:91-105; `dedup_reduce` linear.hip:2387-2398), then `reduce3` sums slice partials as `(A0+A1)+A2` and rounds FP32->BF16 RNE (reduce3.hpp:27-31, collectives.cpp:534).
- Cost: per rank read = distinct active experts * 6,266,880 B + shared/3. Compute balanced 1/3 per route. Wire per rank = 2*(R*5120*4) B/layer (allgather partials). No skew sensitivity in reads/compute; only KV/queue skew separately.

## Different architecture under test
- Whole-expert owner placement across 3 ranks. Rank r owns a slot table of full experts; route (row, topk slot) picked to replica deterministically (lowest per-step owner load, tie replica id). Owner computes all 3 intermediate slices, returns per-route fp32 slice vectors; origin combiner folds routes in ascending logical expert id, adds shared slice last, then `(A0+A1)+A2 -> bf16`. This reproduces v8 bit-exactly (test + proof sketch). Pre-reduced owner return `(p0+p1)+p2` is a counterexample (non-assoc order change).
- Elastic replication: physical slots = 384 + R per layer; R driven by per-step counts (DeepInfer EPLB replica choice + per-step peak greedy placement), plus swap-only R=0 control and online swap cost model. Memory cost explicit: 18,800,640 B * R * 40 layers.
- Order buffer: per row 3-slice route records; reorder slots <= topk-1=5 worst case; chunk rows W -> W*5*3*5120*4 B max; backpressure credits when full, no silent reorder.
- CPU-free: all routed/shared compute on the 3 GPU ranks; no CPU lane. Host only computes placement/window stats.

## Work to remove / savings hypothesis
- Remove redundant read of same hot expert slice on all 3 ranks when few hot experts dominate: EP lets cold ranks skip; elastic replicas cap per-rank active read bytes/compute to <= 1/3 + skew slack. For uniform large active sets EP gives no byte win (same aggregate bytes) and adds wire; only topology/asymmetry/hot skew helps. Wire grows ~9.2x if 3 fp32 slices/route returned; master-dispatch + broadcast keeps x send small. Trade explicit by R, HBM/Link, skew.

## Assumptions / negatives
- Params (H=5120,I=2304,E=384,topk=6,L=40,shared 16,477,440 B/layer) from reference-v8 source. BW/link/FLOPs are parametric assumptions (swept), not hardware measurements. Archived brief numbers only for target workload shape (8 sessions, topk6).
- Negative controls: uniform counts; train-A test-B skew; replica memory/wire overhead; buffer cap 4; CPU-lane alternative with kt default 2.64x slower/route and copy cost; swap threshold.
- Minimal disproof: on moving-trace skew, static/replica plan loses because migration/staleness; on high link latency/low R, EP wire exceeds TP; pre-reduced return mismatches bits.
- Exactness: random + adversarial FP32 vectors, BF16 RNE, topk=6 distinct, shared; compare exact protocol vs v8 reference; hepatic NaN/signed-zero behavior noted.
- Independent validation: future reviewer reruns proto.py on CPU 14 and checks hashes/negative controls; blind test changes seed/skew.
- Hardware protocol (future isolated): 3 gfx1151, 40 layers, 8 slots; cold/warm TTFT, solo/8 decode, prefill 409k, slowest stream, p99 ITL, bitwise greedy/sampled parity vs v8 TP on same traces; counters active slots/rank, wire bytes, buffer high-water, swap count.
- Retention/fallback: keep v8 TP for uniform/no-replica (R=0) and dense; enable owner EP only when planner predicts max-rank read/compute floor > wire+p99 bound; fail closed to TP not CPU.
