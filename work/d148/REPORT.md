# D148 REPORT — per-token vs expert-union bounded-subgroup W2 planner

**Result:** `RESULT: PASS checks=23 failures=0`. L2 CPU cost/schedule simulation + L3 tiny
canonical MXFP4 bit-parity oracle. No hardware/whole-step claim; parameters are explicit defaults.

Inputs read (read-only, manifest pin `d2a8eb22…0334a59` matches `neurons/manifest.sha256`):
`brief.md`, root texts (`official-moe/mxfp4_routed/mlp`, `params.json`), `src/relu2_w2_v4` +
`src/relu2_w2_v2` + `src/bf16_relu2_w2_v2` specs, `prior/a45.txt` (`a8522ff7…920aef`), `prior/a11.md`,
`prior/REPORT.md`. One rank geometry N=1536, K=2400 (G=75×32), dense 1,958,400 B.

## Decision + cost (all terms charged)
- REREAD(1): `bytes=769*A_i+1536*G+64` (768 nibble + 1 list/col, **all 75 scale tiles**,
  64 counts) + `launch + scan + list/decode/dot`.
- UNION(k≤W): same with `A_U=|OR masks|` and `sumA=sum A_i`; adds `k*scan + union_build`.
- DENSE control: `768*K+1536*G=1,958,400`, no scan/list, `launch + decode(K)+dot(k*K)`.
- Planner: per expert ordered-subset DFS (exact C≤8, Fubini(8)=545,835 paths), batch start
  `max(server_free, max arrival)`, rejects grouped member if `finish>deadline` or
  `finish-(arrival+solo)>cap`; objective `(deadline_misses, sum_finish, bytes, cost)`.
Defaults: bw 160 GB/s, launch 5 µs, scan 0.8 µs, union build 0.4 µs, list/decode/dot 0.4 ns/col.

## Overlap matrix (simultaneous, W=8) — decisive table
| C | pattern | A_i | A_u | reread makespan | plan | bytes | sum-finish | makespan | nibble saved |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | identical | 1200 | 1200 | 13.73 | REREAD(1) | 1.038M | 13.73 | 13.73 | 0% |
| 2 | identical | 1200 | 1200 | 27.46 | UNION(2) | 1.038M | 30.82 | 15.41 | 50% |
| 2 | rolling50 | 1200 | 1800 | 27.46 | UNION(2) | 1.499M | 37.54 | 18.77 | 25% |
| 2 | disjoint | 1200 | 2400 | 27.46 | DENSE(2) | 1.958M | 40.24 | 20.12 | 0% |
| 4 | identical | 1200 | 1200 | 54.91 | UNION(4) | 1.038M | 71.87 | 17.97 | 75% |
| 4 | rolling50 | 1200 | 2400 | 54.91 | DENSE(4) | 1.958M | 88.16 | 22.04 | 50% |
| 4 | disjoint | 600 | 2400 | 40.50 | UNION(3)+REREAD(1) | 2.076M | 87.45 | 29.46 | 0% |
| 8 | identical | 1200 | 1200 | 109.82 | UNION(8) | 1.038M | 184.70 | 23.09 | 87.5% |
| 8 | rolling50 | 1200 | 2400 | 109.82 | DENSE(8) | 1.958M | 207.04 | 25.88 | 75% |
| 8 | disjoint | 300 | 2400 | 66.58 | UNION(5)+UNION(3) | 2.076M | 194.82 | 33.06 | 0% |

Bounded W (C=8 identical): W=1→8×REREAD 8.305M/109.82µs, W=2→4×UNION 4.152M/61.63µs,
W=4→2×UNION 2.076M/35.94µs, W=8→1×UNION 1.038M/23.09µs. Strictly monotone; max batch=W.

**Reading:** grouping wins when overlap or scale/launch reuse is real (identical pair 15.41 vs
27.46µs, bytes 2× lower; nibble saving = 1−A_u/ΣA_i). Disjoint reduces nibble saving to 0; it still
wins simultaneous only on saved scale scans/launch, and dense takes over when union approaches K.

## When rereading beats grouping (counterexamples)
1. **Late sparse lane + early 2399-col lane** (arrivals 0/30µs, deadlines 25/40µs):
   planner `DENSE1(1)+REREAD(1)` makespan 36.53µs, sum-finish 55.69, worst-over 0, 0 misses.
   Group-all dense starts at 30, finishes **50.12µs**, misses B deadline 40 (A also waits 30+).
2. **Sparse 1-col + half mask simultaneous**: split `REREAD(1)+REREAD(1)` sum-finish 26.78µs,
   worst-over 6.53, deadline B=8 met; group half-union finishes 14.93µs (sum 29.86) and uses
   1.038M vs 1.154M B — lower bytes but loses sparse-user latency/deadline.
3. **Cap=1µs on disjoint C=8**: 8 REREAD chosen; group-all overhead 17.56µs > cap.
4. Late-gap boundary (2 early + 1 late identical half): group through gap 2.5µs, split at 5µs
   (`UNION(3)` @2µs finish 18.69; `UNION(2)+REREAD(1)` @5µs makespan 29.14).
Dense crossover: singleton switches sparse→DENSE1 between A=2000 and A=2200 (scan/list vs
2464 B sparse overhead; full mask dense 19.16 vs sparse 20.94µs); full union DENSE(2)=20.12µs.

## Order, validation, cancellation, isolation
- Tiny canonical (G=8,N=16, strict fmaf lane/group + tree16..1): 40 cases/1920 outputs,
  dense==reread==union **bitwise**, 1029 dead cols, 7949 partial-union cols.
- Validation: scale 255 in all-dead group rejects all modes (mutant skip-dead-scale gets err0);
  nonfinite activation, mask mismatch, group sticky reject whole batch; top-10 dup/OOB rejected.
- Completion order `[u0s1,u1s0,u0s0]` finishes 8.63/8.63/26.87; per-user commit emits `u0:0,1`,
  `u1:0`; payloads exact dense. Same local slot 0 across users keyed `(user,slot)` no collision;
  isolated u1 finish 7.42 vs batched 8.63, payloads unaffected.
- One late lane (0,0,0,40): early `UNION(3)` finishes 16.69 (<40), late REREAD starts 40.00.
- Cancellation: pre-start removes token `UNION(4)→UNION(3)` finish 17.97→16.69; mid-flight at
  2µs keeps survivor finish 17.97, discards only cancelled store, others exact.

## Reproduction / checksums
```
cd work/d148
flock -x <cycle>/limits/6 taskset -c 6 bash -c \
  'ulimit -c 0 -f 16384 -v 650000; g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -o w2_subgroup_planner w2_subgroup_planner.cpp && ./w2_subgroup_planner'
```
```
0df7f92fad5ef46cd05f4d4b63db57c6ec5f2a69a73bda8beab4820911f2afcd  w2_subgroup_planner.cpp
cd31bdd87413f0eb92a4e563da80e51cc7acfc4229745f38ab2288cabc9e4ae6  w2_subgroup_planner
ff12c2fc4411a97f1e517da4e4995c9ec3a5597a29585d1d2521895d194edc7c  run.log
8f8998d9b787652c14b14bc553d34c483bc4f1c359ffa3e1e7390ff4f9bf5d19  PLAN.md
```
Range covered: C∈{1,2,4,8}, W∈{1,2,4,8}, overlap {100,50,0}%, arrival gaps 0..30µs, deadlines
25/40/8µs, cap 1µs. Unknowns: real checkpoint mask A/H overlap, hardware bw/launch/scan, real
multi-expert queue. Next consumer: B/E coordinator. Not formal review; independent pair pending.
