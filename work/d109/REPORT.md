# d109 review — d106 local CDF threshold floor

## Disposition
**ACCEPT the logic on this exact pinned revision.** No correctness blocker found in
`sample_target_f32_floor`/`select_sharded_owner` or its 3 production callers. One
**should-fix test gap**: the patch adds no regression test; existing 100-draw `>=90`
tests would not pin the rounding-up boundary. Low-priority nit: helper is non-static
in the internal header while only called in its own TU. Nothing here establishes
end-to-end double-distribution parity; the local operation is exact.

## Exact inputs / artifacts
- `candidate.patch` `ddac646acdd2629d3966878ba22fe3bc4c626b9bd6ebea0c8d33ca852a62d748`
- `manifest.sha256` `20c86e92bcc395f8022662d3a51c4ee59466aec37f76a78cbc1d7a4f72686374`
- `sha256sum -c manifest.sha256`: **253/253 OK**
- Candidate file hashes:
  - `collectives.cpp` `ff0da9ff...e6946182`
  - `spec.cpp` `6555c96d...49a426`
  - `forward.cpp` `07f95303...5fafe`
  - `runtime_internal.hpp` `32ac1b95...99e1ad`
  - `runtime_ops.hip` `891af0af...213cf3` (unchanged vs base)
  - `tests/test_runtime.cpp` `2642743b...eb0cfa` (unchanged vs base)
- Base `collectives.cpp` `db5700ca...eda356`; extracted exact bodies
  `work/d109/extracted.inc` `905935f4...2b3d`.
- Harness: `work/d109/witness.cpp` `b234f294...8b8b6`, binary `cdc988c9...b0d7d`,
  output `work/d109/run.log` `f85f1bec...5002`.
- Repro: `bash work/d109/verify.sh` (taskset CPU 9, one job, `ulimit -v 819200`,
  `ulimit -f 16384`, `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror
  -fno-fast-math -ffp-contract=off`).

## Change / mechanism
- `runtime_internal.hpp:2012-2017`: declares floor helper + status-returning select.
- `collectives.cpp:957-969`: exact binary32 floor in `[0,FLT_MAX]`, +0 for `±0`,
  rejects NaN/±inf/neg/>FLT_MAX, `nextafterf(...,0)` only when nearest rounded up.
- `collectives.cpp:971-1005`: validates `u∈[0,1]`, finite nonneg `w/local_sum`,
  positive `w ⇒ positive sum`, finite positive total; old owner loop/fallback
  unchanged; target is `floor(frac*double(local_sum[chosen]))`; outputs written
  only after all checks pass.
- Callers updated with fail-fast status: `spec.cpp:132-134`, `forward.cpp:2532-2534`
  (bonus), `forward.cpp:2591-2593` (residual). Grep count: **3 production calls**,
  4 existing test calls, 1 helper call.

### Pointwise proof (finite IEEE binary32)
For real `q=frac*local_sum ∈ [0,FLT_MAX]`, let `f=floor_f32(q)`. No binary32 lies
between `f` and `nextafter(f,+inf)`, so for every kernel `inc` (binary32):
`inc > q ⇔ inc > f`; likewise tile gate `gate > q ⇔ gate > f`. Exact when `q` is
a float; upward-nearest (`old=ceil`) drops `inc==ceil`; candidate `floor` keeps it.
Handles subnormal floor to `+0`, `-0→+0` bits, `FLT_MAX` saturation (no overflow),
`u=0` first positive bucket, `u=1` last eligible rank with `frac=1`.

## Executed evidence (`run.log`)
- **Floor direct/oracle**: 201,677 q values (exponents -149..127, ±ulp midpoints,
  subnormals, FLT_MAX/predecessor, 200k random), 1,008,380 neighbor inequalities:
  `pass=1815105 fail=0`; rejects NaN/±inf/neg/>FLT_MAX with output untouched;
  signed zero bits `+0`; every successor test holds.
- **Mutants** (controls): nearest-round `100258` fail q; ceil `201392`;
  floor-1ulp `201673`; floor+1ulp `201675`. All fail pointwise property.
- **Select edges**: `pass=1815154 fail=0` (u=0/-0/1/>1/neg/NaN/inf, w/sum NaN/inf/
  neg/zero, positive w+zero sum, zero total, double overflow `1e308+1e308`,
  -0 zero rank, subnormal sum, FLT_MAX near-1 floor, failure outputs untouched).
- **Concrete boundary witnesses**:
  - bonus/spec sample (`n=2`, logits `{0,-0.69314718}`, `S=1.5`):
    reachable Rng `k=6004799502960661`, `u=0.66666666664446217`,
    `q=0.99999999996669331`; new target `0x3f7fffff`, old `0x3f800000`;
    newTok=0, oldTok=1, exact-q pointTok=0 (old drops bucket `inc=1`).
  - residual (`n=3` p `{0,-1,-3}` q `{-1,-2,-0.5}`, `rsum=0.511430442`,
    `inc0=0.373885602`, `u=0.73105855811374731`): new `0x3ebf6dee`, old `0x3ebf6def`;
    newTok=0, oldTok=1, pointTok=0.
- **Boundary injection sweep**: sample `18412` boundaries, old misses `18389`
  (99.88%), new misses `0`; residual `4854`, old misses `4834` (99.59%), new `0`.
- **Random 3-rank stress**: 8 sample cases ×400 draws (temps 1.0/0.7/1.5, lengths
  1021/769/513, distinct rank maxima) + 8 residual cases ×300 draws:
  `owner_mismatch=0`, `new!=pointwise=0`, `old!=pointwise=0` on random draws
  (rounding zone is narrow), old==new all 5600 draws; stats-vs-sample tile total
  differed in 3/8 sample cases by ULP.
- **End-to-end is NOT exact** (distinct from pointwise):
  - sample `u=0.66666666666666663,k=6004799503160661`: shardTok=1, doubleRefTok=0,
    shard switch `...660`, ref switch `...6973016`, `pointEq=1`.
  - residual `u=0.73105855813595177,k=6584790100014169`: shardTok=1,
    doubleRefTok=0, shard switch `...14168`, ref switch `...8187`, `pointEq=1`.
  Causes: float stats sum vs sample tile order, `expf` vs double `exp`, float
  reciprocal temperature (`spec_inv_temp`), residual `float(1/sum_v)`.
- **Hot path CPU**: select base `2.474 ns/call`, candidate `6.911 ns/call`,
  `+4.437 ns` (+179%, 5-run medians interleaved A/B-ish in fixed handler).
  Worst case ≤~128 selects/verify step + ≤256/draft depth = **0.57–1.14 µs**
  added; no RNG draws, launches, copies, locks or allocations added.
- **Alloc/state/RNG**: pure stack output; no statics; `Rng` draw count/seed formulas
  unchanged (`spec.cpp:129-133`, `forward.cpp:2493-2533`). Failure returns before
  `h_samp`/task push/GPU sample (spec), before residual sample (forward), and
  `run_step` marks fabric fatal on any nonzero forward status (`engine.cpp:2051-2055`).
- **Rank agreement**: all ranks exchange identical stats/r_sums then run same
  deterministic host floor/owner loop with same `me`-independent target; validation
  sees identical bits, so all ranks return same owner/status at same loop index.
- **Sparse/bonus**: bonus uses `logits_verify_stats`+`logits_sample_shard` (same
  witness); spec draft uses `logits_softmax_stats` (same block sum)+sample shard;
  residual uses residual sum/sample; `pending_q_sparse` is CPU double
  (`forward.cpp:3149-3175`) and never calls select/local_target — unaffected.

## Findings (line-anchored)
1. **Should-fix — no regression test pins the fixed boundary** (`runtime/tests/test_runtime.cpp`
   unchanged hash; `6734-6749`, `6785-6800`, `6814-6815`). Existing tests do 100
   random draws with `>=90` matches / `1e-5` CDF tolerance; old and candidate both
   pass those. Add direct `sample_target_f32_floor` table (subnormal, midpoint±,
   FLT_MAX pred/max, `-0`, rejects) + the two concrete `u/k` witnesses above +
   invalid-status/output-untouched checks. Test check would catch a revert to
   `float(frac*sum)`.
2. **Nit — helper visibility** (`runtime_internal.hpp:2015` vs only use at
   `collectives.cpp:1001`): make `static` if no unit test will call it, else use it
   for finding #1. No dead code / no ABI export (`runtime/runtime.map` has `local:*`).

## Remaining limitations / non-findings
- Validation makes failure effectively unreachable from current producers
  (`exchange_softmax_stats`/`exchange_residual_sums` already reject NaN/inf/neg;
  residual outer check rejects zero/nonfinite total); statuses are consistent and
  fail-closed. `E_INVALID` vs `E_PROTOCOL` is log/API-cosmetic only.
- Floor relies on normal host binary32 `static_cast`/`nextafterf`; runtime does not
  set MXCSR, so a client enabling FTZ/DAZ could flush subnormal targets. Default
  Linux MXCSR is safe; not introduced by patch.
- No HIP/device run per assignment; simulator reuses exact warp scan/block-sum
  order and `std::exp(float)`, but device `expf` bit equality is not measured.
- End-to-end distribution parity remains approximate (ULP CDF shifts + rank-max
  scaling); this patch only fixes the local threshold-narrowing loss.
