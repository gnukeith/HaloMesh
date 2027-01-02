# d116 V03 blind review — REPORT

## Disposition

**ACCEPT source; no source blockers.** Patch is a narrowly correct binary32-floor
threshold + input-validation/status fix. End-to-end double-reference parity is **not**
exact (pre-existing float stats/scan/tile-guard error, ~0.01–0.5% token flips on dense
N=20k probe); candidate's own witness block pins that honestly, but its new test simulator
is serial-tile not the real GPU Hillis-Steele scan, so a 4-token witness exists where GPU,
serial-sim and double all differ. Non-blocking test-fidelity gap + optional micro-opt below.

## Integrity

- manifest.sha256 SHA256 `059bd18a6343b95a0c1a1e6131db293dda664cb4e512a5f2ad2432b6b8af7dbe` ✓
- candidate.patch SHA256 `71cd81082a9fa2f903f8460185a7d6ef27866da8fb1ddfbd6ce4bc3e21a89f4c` ✓
- `sha256sum -c manifest.sha256`: 504/504 entries OK; 126 base + 126 candidate files =
  manifest sets exactly (no missing/extra). Patch applied to base reconstructs candidate
  byte-exact (`diff -rq` empty). 5 files changed: collectives.cpp, forward.cpp, spec.cpp,
  runtime_internal.hpp, tests/test_runtime.cpp.

## Source/behaviour findings

1. **Floor primitive exact.** `collectives.cpp:957-969`: rejects NaN/Inf/neg/>FLT_MAX,
   canonicalizes ±0 to +0, cast RNE then `nextafterf(f,0)` when rounded up.
   Test 2040 exponent/midpoint probes: 0 floor violations; RNE violates 765.
   Exhaustive `F`=bits 1..2^24-1 at `q=nextafter(F,0)`: floor returns prevfloat exactly,
   RNE returns F (16.77M witnesses). `out` untouched on reject (tested).
2. **Strict-comparison equivalence.** For binary32 `inc`, `tile_end`, `floor(q) <= q <
   nextfloat(floor(q))` makes `inc > float_floor(q)` bit-identical to `double(inc)>q`;
   owner `rem<w[r]` equality goes next rank, matching GPU strict `inc>target`.
   `u=0.5-2^-53,w={2,0,0},ls={2,0,0}`: new target `3f7fffff`→token0, old `3f800000`→token1,
   double→token0.
3. **Real GPU vs test sim vs double.** `runtime_ops.hip:1800-1872,1893-1970` does 32-lane
   shfl_up scan + tile_total guard; test `test_runtime.cpp:6604-6634` does serial tile acc.
   Witness logits `[0,-17,-17,0]` (local_sum=2.0f, target=1.0f): **GPU→token2, serial-sim→
   token3, ideal-float-seq→token3; double→token2 at u=0.5+1e-8, token3 at u=0.5+2.5e-8**.
   So sim is wrong in both directions; 1/100k random-small cases differ.
4. **Dense finite 3-rank fixture (my independent fixture, kVocab split 43104/43104/43072).**
   L1 sharded-vs-double ≤5e-7, max_abs ≤2.34e-7; block_sum vs scan total rel 1e-7..1.2e-6.
   Same-u N=20k stratified vs double `build_distribution`+`sample_distribution`:
   - 1.0/1.0: new 98 (0.49%), old RNE 90, serial-sim 144, scan-consistent 56; gpu!=sim 166;
     residual new/old 5/5.
   - 0.7/0.7: new 2, old 2, sim 2, scan-consistent 1; gpu!=sim 2; residual 0/0.
   - 1.2/0.8: new 9, old 12, sim 11, scan-consistent 11; gpu!=sim 14; residual 0/0.
   Boundary sweep (5000 usable GPU float buckets, `q=nextafter(B,0)`):
   - 1.0: floor misses 10 (guard=10), RNE misses 5000/5000; target changed 5000.
   - 0.7: floor 55 (guard=51), RNE 5000/5000.
   - 1.2/0.8: floor 18 (guard=18), RNE 5000/5000.
   Floor kills threshold skips; residual miss is **tile guard associativity**
   `running_sum+tile_total > target` (`1842`/`1942`) vs `inc=warp_off+scan` (`1841`/`1941`).
   Sparse witness `pl={0,-17,-1000…}, ql[2]=0`: ps0=1.0f vs p0_dbl=0.9999999586; three
   witness_u all exact `integer*2^-53`; target `3f7fffff`; draft/bonus/residual GPU token0
   vs double token1 (token1 unreachable in float CDF). This is the remaining dense-reference
   mismatch: float stats (expf/sum collapse), block-vs-scan order, guard rounding — not floor.
5. **Validation/status/rank.** `collectives.cpp:973-1005`: 300k fuzz (1004 valid, 298996
   reject) 0 status/output mismatches; rejects NaN/Inf/neg/zero-pair/overflow/>1 u; outputs
   written only at 1003-1004. All callers checked: `forward.cpp:2532-2534`, `2591-2593`,
   `spec.cpp:132-134`; `st` propagates through `propose_batch/run_drafts/dfly/dspark`
   (`spec.cpp:1319,1496,1513,1519`). After exchange/combine + `total>0&&finite` guard,
   production w/ls/u are finite/nonneg/valid and Rng<1, so E_INVALID is unreachable
   defensive (all ranks derive identical exchanged stats + identical Rng seeds; residual
   `u_res` same branch; pending-Q/slab rows lockstep → same failure rank-symmetric, no
   one-rank collective hang).
6. **Failure cleanup.** Select failure happens after prior GPU syncs and before next launch;
   `out.handled=true` (`forward.cpp:2489`) is discarded because `forward_execute` returns
   before consuming (`3056-3057`); rank0/worker set `fabric_fatal` (`engine.cpp:2055,2426`),
   teardown wipes SeqState pending_q. No callback/kernel/partial results escape. Only nit:
   `spec_q_slab_mask` bits stay until destroy, harmless on fatal engine.
7. **Perf/contract.** Host select 6.0–6.6 ns → 17.2–17.6 ns (+11 ns/row, ~2.7x primitive);
   floor 5.8–6.3 ns; cast vectorized ~0. ≤64 rows/verify → ≤0.7 µs host/step; no kernel,
   launch, sync, alloc or wire change. Optional: replace `nextafterf` with decrement of
   positive float bits (saves ~libm branch). API/header `runtime_internal.hpp:2012-2017`
   consistent; test includes std::numeric_limits transitively (already pre-existing at
   6148), still cleaner to add `<limits>`.

## Non-blocking findings / suggested smallest next change

- **F1 test fidelity** `test_runtime.cpp:6604-6634`: replace serial `acc` with exact
  32-lane shfl_up tree + guard; add 4-token `[0,-17,-17,0]` witness (serial=3, GPU=2,
  double=2/3 by u). Keeps `sim_softmax_stats`/residual_sum block trees (already exact).
- **F2 kernel guard parity** `runtime_ops.hip:1842/1942`: on `guard` false, still run hit
  ballot (or recompute guard as `running + warp_off + scan` max) to remove 0.2–1.1%
  boundary-tile skips; measure cost. Not needed for V03 threshold contract.
- **F3 docs** `collectives.cpp:957` comment says "in [0,FLT_MAX]" but -0 accepted→+0;
  fine.

## Artifacts (work/d116)

`PLAN.md`, `native_diff.cpp` (exact funcs + GPU scan/guard + double ref + RNE control),
`candidate_fns.inc` (sed candidate 929-1006), `base_fn.inc` (base 956-978),
`candidate_test_extract.cpp` (candidate test block 6981-7249 + lambdas; passes),
`run.sh` (g++ -O3 -fno-fast-math -ffp-contract=off, ulimit -v 819200 -f 16384,
taskset -c 4), `out.log`. Mutation control: swapping `sample_target_f32_floor` to plain cast
fails extracted test at `nextafter(flt_max,0)` check (`test_runtime.cpp:7001`).

SHA256: native_diff.cpp `9b9297ce…acc226`; candidate_fns.inc `f9fe7ae9…3d6918`;
candidate_test_extract.cpp `47d427c8…6d49`; out.log `c4eb581a…8027`.
Command: `work/d116/run.sh` (59 s CPU, max RSS well <800 MiB; kernel source untouched).
